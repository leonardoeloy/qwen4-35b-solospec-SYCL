from pathlib import Path
import fcntl,sys,subprocess,os,json,urllib.request,time,signal,pathlib,itertools,hashlib,contextlib,socket
from q4bench import P,run,score,model,infer
router='research-only.service'
prod=P.parents[1]/'cyber-frost/models.ini'
server=P.parents[1]/'qwen4-35b-a3b/build-indexer/bin/llama-server'

def unit(action):
    subprocess.run(['systemctl','--user',action,router],check=True)
def warm_router():
    # A systemd start may complete before the socket is listening.
    deadline=time.monotonic()+30
    while True:
        try:
            with urllib.request.urlopen('http://127.0.0.1:18080/health',timeout=2) as f:
                if json.load(f).get('status')=='ok':break
        except (OSError,ValueError):
            pass
        if time.monotonic()>=deadline:
            raise TimeoutError('production router did not become ready')
        time.sleep(.5)
    infer(18080,'Reply OK.',4)

def idle():
    with urllib.request.urlopen('http://127.0.0.1:18080/v1/models',timeout=5) as f:
        if [m['id'] for m in json.load(f)['data'] if m['status']['value']=='loaded'] != [model]:
            return False
    with urllib.request.urlopen(f'http://127.0.0.1:18080/slots?model={model}',timeout=10) as f:
        slots=json.load(f)
    return len(slots)==1 and slots[0]['n_ctx']==131072 and slots[0]['is_processing'] is False
def candidates():
    yield dict(depth=3,match=0,span=0,threads=6,wide=1,conv=1,split=40,control=True)
    yield dict(depth=3,match=0,span=0,threads=6,wide=1,conv=1,split=40,compact=1)
    yield dict(depth=3,match=0,span=0,threads=6,wide=1,conv=1,split=40,graph=1,retry=1)
    for xmx in (256,16):
        yield dict(depth=3,match=0,span=0,threads=6,wide=1,conv=1,split=40,xmx=xmx)
    for sched in [0]:
        yield dict(depth=3,match=0,span=0,threads=6,wide=1,conv=1,split=40,sched=sched)
    for split,depth in [(36,3),(40,2),(40,5),(30,3)]:
        yield dict(depth=depth,match=0,span=0,threads=6,wide=1,conv=1,split=split)
    for depth,match,span in [(3,12,64),(5,12,64),(2,12,64),(4,12,64),(6,16,96),(1,12,64),(3,16,96),(5,8,32)]:
        yield dict(depth=depth,match=match,span=span,threads=6,wide=1,conv=1)
def key(a):
    return hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()[:12]
def pf_screen(lead):
    return dict(tiles=True,reference='reuse',variant=f'pf{lead}',rev=4)

def pf_worth_testing(result):
    import statistics
    if not result.get('exact'):return False
    rows=result['tiles']
    expected={(m,c) for m in (512,2048) for c in range(5)}
    if len(rows)!=10 or {(r['M'],r['columns']) for r in rows}!=expected:return False
    rates=[r['ratio'] for r in rows]
    return min(rates)>=0.97 and statistics.geometric_mean(rates)>=1.01

def ffn_config(mode):
    a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),ffn=mode)
    a['peer']=int(mode.split('-')[0])
    if a['peer'] not in (0,40,64,80):raise ValueError('unsafe mirror size')
    a['ffn_sha']=hashlib.sha256(backend_path(a).read_bytes()).hexdigest()
    return a

def ffn_frontier(seen):
    if not (P/'build/ffn/libggml-sycl.so.1').is_file():return
    for mode in ('0','80','64','40'):
        cfg=ffn_config(mode)
        result=seen.get(key(cfg))
        if result is None:
            if not (P/'trials'/key(cfg)).exists():return cfg
            return
        if result.get('repeat',{}).get('parity') and result.get('agent',{}).get('ok') is False:
            # A failed tool run stays disqualified. Diagnose it and its
            # no-peer control without retrying for a better score.
            for probe in dict.fromkeys((mode,'0')):
                audit=dict(ffn_config(probe),stability=True)
                if key(audit) not in seen and not (P/'trials'/key(audit)).exists():
                    return audit
            return
        if not (result.get('repeat',{}).get('parity') and result.get('agent',{}).get('ok')
                and result.get('ffn_layers')==40 and result.get('context')==131072):
            return

def q8_config(*variants):
    cfg=ffn_config('0')
    for name in variants:
        if name not in ('q8chunk','q8direct','q8scale'):raise ValueError(name)
        cfg[name]=hashlib.sha256((P/'build'/(name+'.so')).read_bytes()).hexdigest()
    return cfg

def floor(r):
    if r.get("config",{}).get("drift_source"):return 0
    if not (r.get('score',{}).get('parity') and r.get('repeat',{}).get('parity')
            and r.get('agent',{}).get('ok') and r.get('context')==131072
            and r.get('ffn_layers')==40 and not r.get('error')):return 0
    return min(r['repeat']['floor'],r['agent']['floor'])

def q8_frontier(seen):
    if not (P/'build/ffn/libggml-sycl.so.1').is_file():return
    parent=seen.get(key(ffn_config('0')),{})
    if not parent.get('repeat',{}).get('parity'):return
    arms={}
    for name in ('q8chunk','q8direct','q8scale'):
        if not (P/'build'/(name+'.so')).is_file():continue
        cfg=q8_config(name)
        if key(cfg) not in seen:
            if not (P/'trials'/key(cfg)).exists():return cfg
            return
        arms[name]=cfg
    # K=256 and K=2048 are disjoint. Stack only individually successful
    # dispatches. Test the best short-row variant with the long-row patch.
    shorts=[k for k in arms if k!='q8scale' and floor(seen[key(arms[k])])>=floor(parent)]
    if 'q8scale' in arms and shorts and floor(seen[key(arms['q8scale'])])>=floor(parent):
        short=max(shorts,key=lambda k:floor(seen[key(arms[k])]))
        cfg=q8_config(short,'q8scale')
        if key(cfg) not in seen:
            if not (P/'trials'/key(cfg)).exists():return cfg
            return
        arms['combined']=cfg
    for cfg in sorted(arms.values(),key=lambda c:floor(seen[key(c)]),reverse=True):
        if floor(seen[key(cfg)])<=floor(parent):continue
        audit=dict(cfg,stability=True)
        if key(audit) not in seen and not (P/'trials'/key(audit)).exists():return audit

def ranked_config(quota):
    if quota not in (45,50,55):raise ValueError('invalid peer quota')
    cfg=dict(q8_config('q8direct'),peer=80,ffn='ranked',placement_source='3f13f8f57ba1',quota=quota)
    cfg['ffn_sha']=hashlib.sha256(backend_path(cfg).read_bytes()).hexdigest()
    cfg['order_sha']=hashlib.sha256((P/'trials'/cfg['placement_source']/'ranking.json').read_bytes()).hexdigest()
    return cfg

def ranked_frontier(seen):
    if not all((P/f).is_file() for f in ('build/ranked/libggml-sycl.so.1',
        'build/q8direct.so','trials/3f13f8f57ba1/ranking.json')):return
    parent=seen.get(key(q8_config('q8direct')),{})
    if not floor(parent):return
    tested=[]
    for quota in (50,45,55):
        cfg=ranked_config(quota)
        r=seen.get(key(cfg))
        if r is None:
            if not (P/'trials'/key(cfg)).exists():return cfg
            return
        if not r.get('repeat',{}).get('parity') or 'error' in r:return
        if not r.get('agent',{}).get('ok'):
            audit=dict(cfg,stability=True)
            if key(audit) not in seen and not (P/'trials'/key(audit)).exists():return audit
            break
        if quota==50 and floor(r)<0.97*floor(parent):return
        if quota==50 and floor(r)>1.05*floor(parent):
            audit=dict(cfg,stability=True)
            if key(audit) not in seen and not (P/'trials'/key(audit)).exists():return audit
        tested.append(cfg)
    if tested:
        best=max(tested,key=lambda cfg:floor(seen[key(cfg)]))
        if floor(seen[key(best)])>floor(parent):
            audit=dict(best,stability=True)
            if key(audit) not in seen and not (P/'trials'/key(audit)).exists():return audit

def direct_config(attention,expert):
    cfg=ranked_config(50)
    if expert:
        cfg.update(remote_ffn=True,ffn='ranked-direct')
        cfg['ffn_sha']=hashlib.sha256(backend_path(cfg).read_bytes()).hexdigest()
    if attention:
        cfg.update(remote_return=True,q8split=hashlib.sha256((P/'build/q8remote.so').read_bytes()).hexdigest())
    return cfg

def long_checks(mode,trace):
    import re
    counts={}
    for bit,op,names in [(1,'weighted',['ffn_moe_out']),(2,'hcpost',['hc_combine','l_last'])]:
        if not mode&bit:continue
        expected=sorted(f'{name}-{i}' for name in names for i in range(40))
        hits=re.findall(r'q4_long_'+op+r' verified (\S+) n=(\d+)',trace)
        for low,high in ((13,256),(257,512)):
            actual=sorted(name for name,n in hits if low<=int(n)<=high)
            if actual!=expected:
                raise RuntimeError(f'{op} verification missing {low}-{high} ({len(actual)}/{len(expected)})')
            counts[f'{op}_{low}']=len(actual)
    return counts

def store_checks(writes,trace):
    import re
    rows=[tuple(map(int,m)) for m in re.findall(r'q4_store verified layer=(\d+) n=(\d+) writes=(\d+)',trace)]
    expected=sorted((i,b) for i in range(40) if i%4!=3 for b in (False,True))
    if sorted((i,n==12) for i,n,w in rows)!=expected or any(w!=writes or not 2<=n<=12 for i,n,w in rows):
        raise RuntimeError(f'store verification missing ({len(rows)}/60)')
    return len(rows)*writes

def recurrence_checks(cols,trace):
    import re
    rows=[tuple(map(int,m)) for m in re.findall(r'q4_recurrence verified bank=(\d+) n=(\d+) cols=(\d+)',trace)]
    if sorted(i for i,n,w in rows)!=list(range(1,31)) or any(w!=cols or not 2<=n<=12 for i,n,w in rows):
        raise RuntimeError(f'recurrence verification missing ({len(rows)}/30)')
    return len(rows)*6

def shared_checks(mode,trace):
    import re
    rows=[tuple(map(int,m)) for m in re.findall(r'q4_shared verified layer=(\d+) n=(\d+) joint=(\d+) alias=(\d+)',trace)]
    result={}
    for lo,hi in ((2,12),(13,256),(257,512)):
        part=[(i,f,b) for i,n,f,b in rows if lo<=n<=hi]
        joint=int(mode==2 or (mode==3 and lo==2))
        if sorted((i,f) for i,f,b in part)!=[(i,joint) for i in range(40)]:
            raise RuntimeError(f'shared verification missing {lo}-{hi} ({len(part)}/40)')
        result[lo]=dict(verified=len(part),scratch=sum(b for _,_,b in part))
    if len(rows)!=120:raise RuntimeError('invalid shared coverage')
    return result

def short_expert_checks(mode,trace):
    import re
    for name,op in (('pair','pair'),('dense','dense')):
        markers=re.findall(r'q4_short_'+name+r' mode=(\d+) routes=(\d+)',trace)
        rows=re.findall(r'q4_'+op+r' verified bank=(\d+) nt=(\d+)',trace)
        expected=sorted((i,32) for i in range(1,41) for device in (0,1))
        if markers!=[(str(mode),'32')] or sorted((int(i),int(n)) for i,n in rows)!=expected:
            raise RuntimeError(f'incomplete short expert {name} verification')
    return 160

def flat_prompt_checks(trace):
    import re
    rows=re.findall(r'q4_flat_prompt M=(\d+) large=(\d+)',trace)
    if sorted(rows)!=sorted((m,n) for m in ('512','2048') for n in ('0','1')):
        raise RuntimeError('flat expert projection coverage missing')
    return len(rows)

def route_consistency_checks(trace,wide=False):
    import re
    hits=sorted((int(n),int(l)) for n,l in re.findall(r'q4_route_snapshot width=(\d+) layer=(\d+)',trace))
    if hits!=[(n,l) for n in ((8,12) if wide else (8,)) for l in [0,1,2,*range(23,38)]]:
        raise RuntimeError('unexpected routing snapshot coverage '+str(hits))
    return len(hits)

def check_remote(a,result,trace):
    if a.get('scale_tile'):
        import scale_tile
        result['scale_tile']=scale_tile.checks(trace,a.get('full_context') or a.get('stability'))
    if a.get('route_consistent'):result['route_consistent_checks']=route_consistency_checks(trace,a.get('route_wide',False))
    if a.get('peer_rows'):
        import peer_rows
        result['peer_rows_checks']=peer_rows.checks(trace)
        rank=json.loads((P/'trials'/a['placement_source']/'ranking.json').read_text())
        result['peer_sim']={ref:peer_rows.simulate(P/'trials'/ref/'routes.txt',rank)
                            for ref in ('3f13f8f57ba1','64624a2e5590')}
    if a.get('flat_prompt'):result['flat_checks']=flat_prompt_checks(trace)
    if a.get('short_expert'):result['short_expert_checks']=short_expert_checks(a['short_expert'],trace)
    if 'q4_shared mismatch' in trace:raise RuntimeError('shared verification missing due to byte mismatch')
    if a.get('shared_gate'):result['shared_checks']=shared_checks(a['shared_gate'],trace)
    if a.get('middle'):
        from middle_widths import coverage
        result['middle_checks']=coverage(trace,a['middle'],not (a.get('full_context') or a.get('stability')))
    if a.get('learned_stop'):
        if f"q4_learned_stop threshold={a['early']:.3f}" not in trace:
            raise RuntimeError('missing fitted proposal gate')
        result['learned_stop']=trace.count('q4_draft 2 ')
    if a.get('gdn_cols'):result['recurrence_checks']=recurrence_checks(a['gdn_cols'],trace)
    if a.get('store_writes'):result['store_checks']=store_checks(a['store_writes'],trace)
    if a.get('long_fusion'):result['long_checks']=long_checks(a['long_fusion'],trace)
    if a.get('layout_mode') and a.get('quota')==52:
        import re
        layers=re.findall(r'q4_ffn layer=(\d+) peer=80 ranked=52\b',trace)
        if sorted(map(int,layers))!=list(range(40)):raise RuntimeError('refined quota inactive')
        result['quota_checks']=len(layers)
    for flag in ('route_stage','route_clear'):
        if not a.get(flag):continue
        import re
        hits=re.findall(r'q4_'+flag+r' verified layer=(\d+) n=(\d+)',trace)
        if sorted(int(i) for i,n in hits)!=list(range(40)) or any(not 2<=int(n)<=12 for i,n in hits):
            raise RuntimeError('incomplete fused primary schedule')
        result[flag+'_checks']=len(hits)
    if a.get('q8out'):
        import re
        found={}
        for layer,kind,width in re.findall(r'q4_output verified blk\.(\d+)\.(ssm_out|attn_output)\.weight rows=2048 width=(\d+)',trace):
            found.setdefault(int(width),[]).append((int(layer),kind))
        expected=[(i,'attn_output' if i%4==3 else 'ssm_out') for i in range(40)]
        if (not found or not set(found)<={4,8,12} or
                (not a.get('full_context') and set(found)!={4,8,12}) or
                any(sorted(entries)!=expected for entries in found.values())):
            raise RuntimeError(f'output split validation incomplete {[(w,len(v)) for w,v in found.items()]}')
        result['output_checks']={w:len(v) for w,v in found.items()}
    if a.get('fit_head'):
        if f"loading draft model '{P}/build/draft-head-fit.gguf'" not in trace:
            raise RuntimeError('fitted draft head not active')
        result['fit_verified']=True
    if a.get('replay_gate'):
        import re
        rows=[tuple(map(int,m)) for m in re.findall(r'q4_gate verified layer=(\d+) n=(\d+)',trace)]
        if sorted(i for i,_ in rows)!=[i for i in range(40) if i%4!=3] or any(
                not 2<=n<=12 for _,n in rows):
            raise RuntimeError(f'incomplete gated normalization coverage {rows}')
        result['gate_checks']=len(rows)
    if a.get('replay_window'):
        import re
        rows=[tuple(map(int,m)) for m in re.findall(r'q4_window verified layer=(\d+) n=(\d+)',trace)]
        if sorted(i for i,_ in rows)!=[i for i in range(40) if i%4!=3] or any(
                not 2<=n<=12 for _,n in rows):
            raise RuntimeError(f'incomplete history append coverage {rows}')
        result['window_checks']=2*len(rows)
    if a.get('replay_conv'):
        import re
        rows=[tuple(map(int,m)) for m in re.findall(r'q4_replay_conv verified layer=(\d+) temp=(\d+) n=(\d+)',trace)]
        if sorted(i for i,_,_ in rows)!=[i for i in range(40) if i%4!=3] or any(
                flag not in (0,1) or not 2<=width<=12 for _,flag,width in rows):
            raise RuntimeError('incomplete replay convolution coverage')
        result['conv_checks']=len(rows)
        result['conv_temp']=sum(t for _,t,_ in rows)
    if a.get('replay_gather'):
        import re
        layers=sorted(map(int,re.findall(r'q4_replay_gather verified layer=(\d+)',trace)))
        if layers!=[i for i in range(40) if i%4!=3]:
            raise RuntimeError(f'incomplete recurrent gather coverage {layers}')
        result['replay_checks']=3*len(layers)
    if a.get('prompt_pack'):
        import re
        tag='q4_dense_prompt' if a.get('dense_prompt') else 'q4_prompt_pack'
        if a.get('layout_mode'):tag=f"q4_layout{a['layout_mode']}"
        if a.get('transpose_prompt'):tag='q4_transpose_prompt'
        if a.get('split_prompt'):
            tag='q4_split_prompt'
            rows=[tuple(map(int,row)) for row in re.findall(
                r'q4_prompt_routes layer=(\d+) n=(\d+) left=(\d+) right=(\d+) cap=(\d+)',trace)]
            for big in (False,True):
                part=[r for r in rows if (r[1]>256)==big]
                if sorted(r[0] for r in part)!=list(range(40)) or any(
                    cap!=a['split_prompt'] or not 0<left+right<=8*n for _,n,left,right,cap in part):
                    raise RuntimeError('incomplete two-GPU prompt routing')
                left=sum(r[2] for r in part)
                right=sum(r[3] for r in part)
                if min(left,right)<=0:raise RuntimeError('empty prompt partition')
                result.setdefault('prompt_partitions',{})['large' if big else 'small']={
                    'local':left,'peer':right,'fraction':right/(left+right)}
        matches=re.findall(tag+r' layer=(\d+) n=(\d+)',trace)
        for big in (False,True):
            layers=sorted(int(layer) for layer,n in matches if (int(n)>256)==big)
            if layers!=list(range(40)):raise RuntimeError(f'prompt pack coverage {big} {len(layers)}')
        result['prompt_pack_checks']=len(matches)
    if a.get('prompt_q6'):
        import re
        shapes=set(re.findall(r'q4_prompt_q6 K=(\d+) M=(\d+)',trace))
        if shapes!={('2048','512'),('512','2048')}:raise RuntimeError('prompt Q6 projection coverage missing')
        result['prompt_shapes']=sorted(shapes)
    if a.get('weighted'):
        import re
        hits=re.findall(r'q4_weighted verified ffn_moe_out-(\d+) n=(\d+)',trace)
        if sorted(int(layer) for layer,n in hits if 2<=int(n)<=12)!=list(range(40)):
            raise RuntimeError(f'incomplete expert reduction ({len(hits)}/40)')
        result['weighted_checks']=len(hits)
    if a.get('hcpost'):
        import re
        names=re.findall(r'q4_hcpost verified ([^ ]+) n=\d+',trace)
        if len(names)!=80 or set(names)!={f'{name}-{i}' for i in range(40) for name in ('hc_combine','l_last')}:
            raise RuntimeError(f'incomplete residual verification ({len(names)}/80)')
        result['post_checks']=len(names)
    if a.get('stagger'):
        import re
        layers=re.findall(r'q4_stagger layer=(\d+)',trace)
        if sorted(map(int,layers))!=list(range(40)):raise RuntimeError('incomplete stagger coverage')
        result['stagger_checks']=len(layers)
    if a.get('input_mode'):
        import re
        expected=int(a['input_mode'] in ('pull','dualpack','localpack'))
        rows=re.findall(r'q4_fused_input layer=(\d+) pull=(\d+)',trace)
        if a['input_mode']=='localpack':
            rows=re.findall(r'q4_local_pack layer=(\d+) pull=(\d+)',trace)
        if a['input_mode']=='dualpack':
            rows=re.findall(r'q4_dual_pack layer=(\d+) push=(\d+)',trace)
        if sorted((int(i),int(m)) for i,m in rows)!=[(i,expected) for i in range(40)]:
            raise RuntimeError('incomplete fused input checks')
        result['input_checks']=len(rows)
    if a.get('short_split'):
        import re
        pairs=re.findall(r'q4_(?:extra|q8split) verified blk\.(\d+)\.[^\n]*width=([23])\b',trace)
        coverage={w:{int(l) for l,n in pairs if int(n)==w} for w in (2,3)}
        for width,layers in coverage.items():
            if a.get('learned_stop') and width==2 and not layers:continue
            if layers!=set(range(40)) and (layers or not a.get('full_context')):
                raise RuntimeError(f'Incomplete short attention at {width} rows: {len(layers)} layers')
        result['short_checks']={w:len(layers) for w,layers in coverage.items()}
    if a.get('head_rows'):
        import re
        widths=set(map(int,re.findall(r'q4_headsplit verified [^\n]*rows=248320 width=(\d+)',trace)))
        if 4 not in widths or not any(n>=8 for n in widths):
            raise RuntimeError('missing target head validation')
        if a.get('short_head') and not a.get('full_context') and not ({3} if a.get('learned_stop') else {2,3})<=widths:
            raise RuntimeError('missing short target projection validation')
        result['head_widths']=sorted(widths)
    if a.get('allpools'):
        import re
        dispatch=re.findall(r'q4_allpools active draft=([01]) pools=(\d+) limit=(\d+)',trace)
        if {x[0] for x in dispatch}!={'0','1'} or any(not 0<int(n)<=int(limit) for _,n,limit in dispatch):
            raise RuntimeError('missing or invalid short-pool dispatch')
        result['allpools_checks']=dispatch
    if a.get('poolmask'):
        import re
        checks=[tuple(map(int,v)) for v in re.findall(r'q4_pool verified device=(\d+) cols=(\d+) rows=(\d+)',trace)]
        mode=a.get('maskdecode',3)
        expected={dev for dev in (0,1) if mode & (2-dev)}
        if {v[0] for v in checks}!=expected:raise RuntimeError('missing pooled attention validation')
        if a.get('maskdecode') and any(n>12 for _,_,n in checks):raise RuntimeError('unexpected prefill mask')
        if a.get('full_context') and not any(cols>65536 for _,cols,_ in checks):
            raise RuntimeError('missing long attention validation')
        result['pool_checks']=checks
    if a.get('draft_vocab'):
        if f"q4_vocab verified prefix={a['draft_vocab']} tail=1024" not in trace:
            raise RuntimeError('draft vocabulary verification missing')
        result['draft_rows']=a['draft_vocab']+1024
    if a.get('paired'):
        import re,collections
        counts=collections.Counter(map(int,re.findall(r'q4_pair verified bank=(\d+)',trace)))
        if counts!={i:2 for i in range(1,41)}:raise RuntimeError('missing paired GEMM checks')
        result['paired_checks']=sum(counts.values())
    if a.get('wide16'):
        import re,collections
        for label in ('pair16','dense16'):
            counts=collections.Counter(map(int,re.findall(r'q4_'+label+r' verified bank=(\d+) nt=128',trace)))
            if counts!={i:2 for i in range(1,41)}:raise RuntimeError('missing full-width '+label+' checks')
            result[label+'_checks']=sum(counts.values())
    if a.get('route_pack'):
        import re,collections
        counts=collections.Counter(map(int,re.findall(r'q4_routes verified bank=(\d+)',trace)))
        if counts!={i:2 for i in range(1,41)}:raise RuntimeError('missing route checks')
        result['route_checks']=sum(counts.values())
    if a.get('dense_down'):
        import re,collections
        counts=collections.Counter(map(int,re.findall(r'q4_dense verified bank=(\d+)',trace)))
        if counts!={i:2 for i in range(1,41)}:raise RuntimeError('missing dense down checks')
        result['down_checks']=sum(counts.values())
    if a.get('remote_ffn'):
        import re
        ids={int(s) for s in re.findall(r'q4_remote_checked layer=(\d+)',trace)}
        if ids!=set(range(40)):raise RuntimeError('Incomplete peer scatter validation')
        result['remote_layers']=len(ids)
    if a.get('q8split'):
        result['attention_checks']=[l for l in trace.splitlines() if 'q4_q8split verified' in l]
        if a.get('attn_parts'):
            import re
            from attention_balance import offsets
            widths={}
            for layer,local,remote,direct,n in re.findall(
                    r'q4_balance verified blk\.(\d+)\.\S+ local=(\d+) remote=(\d+) direct=(\d+) width=(\d+)',trace):
                layer,local,remote,direct,n=map(int,(layer,local,remote,direct,n))
                rows=8192 if layer%4==3 else 12288
                if (local!=offsets(rows,a['attn_parts'])[0] or local+remote!=rows or
                        direct!=int(a['attn_direct']) or n not in (4,*range(8,17))):
                    raise RuntimeError('bad attention partition')
                widths.setdefault(n,[]).append(layer)
            if 4 not in widths or any(sorted(v)!=list(range(40)) for v in widths.values()):
                raise RuntimeError('incomplete attention partition')
            result['balance_widths']=sorted(widths)
        if a.get('parallel_reduce'):
            import re
            pairs=re.findall(r'q4_(?:q8split|reduce) verified blk\.(\d+)\.[^\n]*width=(\d+)',trace)
            coverage={int(w):{int(j) for j,n in pairs if n==w} for _,w in pairs}
            if 4 not in coverage or any(group!=set(range(40)) for group in coverage.values()):
                raise RuntimeError('incomplete reduction coverage')
            result['reduction_widths']=sorted(coverage)
        if len(result['attention_checks'])!=40:raise RuntimeError('Attention dispatch incomplete')

ESIMD_MODES=('blockscale','steps','signed','blocksteps','rows8','grf128','rows8wide')

def short_cutoffs(best,digest,seen):
    def measure(cut):
        return floor(seen.get(key(dict(best,short_split=True,early=cut,q8split=digest)),{}))
    low,high=measure(.55),measure(.75)
    # Only refine when both endpoints passed parity and agent checks.
    if not low or not high:return (.55,.75)
    return (.55,.75,.45 if low>high else .65)

def broad_gain(candidate,reference):
    if floor(candidate)<=floor(reference) or floor(reference)<=0:return False
    a,b=candidate['repeat'],reference['repeat']
    required={'agent','code','prose','edit','copy'}
    return (set(a['cases'])==set(b['cases'])==required and a['geomean']>1.05*b['geomean']
            and all(a['cases'][k]['tps']>b['cases'][k]['tps'] for k in required))

def cross_vocab(parent,post,seen,digest):
    # Combine only when both independent changes preserve quality and
    # raise the text floor. Final selection still requires all workflows.
    ref=seen.get(key(parent),{}).get('repeat',{}).get('floor',0)
    def eligible(cfg):
        r=seen.get(key(cfg),{})
        return ref and floor(r)>0 and r['repeat']['floor']>ref
    if not eligible(post):return
    candidates=[dict(parent,draft_vocab=size,vocab_sha=digest) for size in (131072,196608)]
    top=max((cfg for cfg in candidates if eligible(cfg)),key=lambda cfg:floor(seen[key(cfg)]),default=None)
    if top:return dict(post,draft_vocab=top['draft_vocab'],vocab_sha=digest)

def direct_frontier(seen):
    files=['build/ranked/libggml-sycl.so.1','build/remote/libggml-sycl.so.1',
        'build/q8remote.so','build/q8direct.so','trials/3f13f8f57ba1/ranking.json']
    if not all((P/f).is_file() for f in files):return
    prior=floor(seen.get(key(ranked_config(50)),{}))
    if not prior:return
    def absent(cfg):
        return key(cfg) not in seen and not (P/'trials'/key(cfg)).exists()
    winners=[]
    for att,ffn in ((True,False),(False,True),(True,True)):
        if att and ffn and len(winners)!=2:break
        cfg=direct_config(att,ffn)
        if absent(cfg):return cfg
        r=seen.get(key(cfg),{})
        if floor(r)<=prior:continue
        audit=dict(cfg,stability=True)
        if absent(audit):return audit
        stats=seen.get(key(audit),{}).get('quality',{}).get('candidate',{})
        if set(stats)=={'original','fixed'} and all(v['passed']==v['n']==15 for v in stats.values()):
            winners.append(cfg)
    if winners:
        best=max(winners,key=lambda c:floor(seen[key(c)]))
        check=dict(best,full_context=True)
        if absent(check):return check
        if valid_capacity(seen,check):
            base=best
            for variant in ('pair','token','dense','routepack')+ESIMD_MODES+('scatter','poolmask'):
                if not (P/'build'/variant/'libggml-sycl.so.1').is_file() or base.get('remote_ffn'):continue
                cfg=dict(base,paired=True,ffn='ranked-'+variant)
                if variant in ('token','dense','routepack'):cfg['token_pack']=True
                if variant in ('dense','routepack'):cfg['dense_down']=True
                if variant=='routepack':cfg['route_pack']=True
                if variant=='poolmask':
                    cfg.update(token_pack=True,dense_down=True,poolmask=True)
                if variant=='scatter':
                    cfg.update(token_pack=True,dense_down=True,scatter=True,remote_ffn=True)
                if variant in ESIMD_MODES:
                    cfg.update(token_pack=True,dense_down=True,esimd_mode=variant)
                cfg['ffn_sha']=hashlib.sha256(backend_path(cfg).read_bytes()).hexdigest()
                if absent(cfg):return cfg
                if floor(seen.get(key(cfg),{}))>floor(seen[key(best)])*1.01:
                    audit=dict(cfg,stability=True)
                    if absent(audit):return audit
                    stats=seen.get(key(audit),{}).get('quality',{}).get('candidate',{})
                    if set(stats)=={'original','fixed'} and all(v['passed']==v['n']==15 for v in stats.values()):
                        if variant in ESIMD_MODES or variant in ('scatter','poolmask'):
                            confirm=dict(cfg,confirmation=key(cfg))
                            if absent(confirm):return confirm
                            if floor(seen.get(key(confirm),{}))<=1.01*floor(seen[key(best)]):continue
                        cap=dict(cfg,full_context=True)
                        if absent(cap):return cap
                        if valid_capacity(seen,cap):best=cfg
            models=[]
            graph=P/'build/allpools/libllama.so.1'
            if graph.exists():
                models.append(dict(best,allpools=hashlib.sha256(graph.read_bytes()).hexdigest()))
            decoder=P/'build/maskdecode/libllama.so.1'
            if decoder.exists() and best.get('ffn')=='ranked-dense':
                sha=hashlib.sha256(decoder.read_bytes()).hexdigest()
                masksha=hashlib.sha256(backend_path(dict(poolmask=True)).read_bytes()).hexdigest()
                for mode in (3,1,2):
                    models.append(dict(best,ffn='ranked-poolmask',ffn_sha=masksha,poolmask=True,maskdecode=mode,graph_sha=sha))
            wide=P/'build/wide16/libggml-sycl.so.1'
            if wide.exists() and best.get('ffn')=='ranked-dense':
                models.append(dict(best,wide16=True,depth=15,ffn='ranked-wide16',
                                   ffn_sha=hashlib.sha256(wide.read_bytes()).hexdigest()))
            head=P/'build/headsplit.so'
            if head.exists():
                digest=hashlib.sha256(head.read_bytes()).hexdigest()
                for size in (62080,93120):
                    cfg=dict(best,head_rows=size,head_sha=digest)
                    models.append(cfg)
                    if seen.get(key(cfg),{}).get('error'):break
            balanced=P/'build/balanced.json'
            if balanced.exists() and best.get('quota')==50 and best.get('peer')==80:
                models.append(dict(best,balanced=True,order_sha=hashlib.sha256(balanced.read_bytes()).hexdigest()))
            short=P/'build/q8short.so'
            if short.exists() and best.get('remote_return'):
                digest=hashlib.sha256(short.read_bytes()).hexdigest()
                for early in short_cutoffs(best,digest,seen):
                    cfg=dict(best,short_split=True,early=early,q8split=digest)
                    models.append(cfg)
                    if seen.get(key(cfg),{}).get('error'):break
            for mode in ('fusion','pull'):
                lib=P/'build'/mode/'libggml-sycl.so.1'
                if lib.exists() and best.get('ffn')=='ranked-dense':
                    cfg=dict(best,input_mode=mode,route_pack=True,remote_ffn=True,scatter=True,
                             ffn='ranked-'+mode,ffn_sha=hashlib.sha256(lib.read_bytes()).hexdigest())
                    models.append(cfg)
                    if seen.get(key(cfg),{}).get('error'):break
                    if mode=='pull' and valid_capacity(seen,dict(cfg,full_context=True)):
                        post=backend_path(dict(hcpost=True))
                        if post.exists():
                            models.append(dict(cfg,hcpost=True,ffn='ranked-hcpost',
                                               ffn_sha=hashlib.sha256(post.read_bytes()).hexdigest()))
                            vocab=P/'build/vocab.so'
                            if vocab.exists():
                                cross=cross_vocab(cfg,models[-1],seen,hashlib.sha256(vocab.read_bytes()).hexdigest())
                                if cross:models.append(cross)
                        weighted=backend_path(dict(weighted=True))
                        if weighted.exists():
                            models.append(dict(cfg,weighted=True,ffn='ranked-weighted',
                                               ffn_sha=hashlib.sha256(weighted.read_bytes()).hexdigest()))
                            vocab=P/'build/vocab.so'
                            if vocab.exists():
                                cross=cross_vocab(cfg,models[-1],seen,hashlib.sha256(vocab.read_bytes()).hexdigest())
                                if cross:models.append(cross)
                        both=backend_path(dict(weighted=True,hcpost=True))
                        if both.exists() and all(any(floor(seen.get(key(c),{})) and c.get(flag)
                                                   and not c.get('draft_vocab') for c in models)
                                                 for flag in ('weighted','hcpost')):
                            models.append(dict(cfg,weighted=True,hcpost=True,ffn='ranked-weightedpost',
                                               ffn_sha=hashlib.sha256(both.read_bytes()).hexdigest()))
            for cfg in models:
                if absent(cfg):return cfg
                ref=seen[key(best)]
                def advances(row):
                    return floor(row)>floor(ref)*1.01 or ((cfg.get('hcpost') or cfg.get('weighted')) and broad_gain(row,ref))
                if advances(seen.get(key(cfg),{})):
                    audit=dict(cfg,stability=True)
                    if absent(audit):return audit
                    stats=seen.get(key(audit),{}).get('quality',{}).get('candidate',{})
                    # Measure reproducibility separately from eligibility. The
                    # original 30-case audit always controls advancement.
                    if (cfg.get('hcpost') or cfg.get('weighted')) and stats and broad_gain(seen[key(cfg)],ref):
                        restart=dict(cfg,confirmation=key(cfg))
                        if absent(restart):return restart
                    if set(stats)=={'original','fixed'} and all(v['passed']==v['n']==15 for v in stats.values()):
                        confirm=dict(cfg,confirmation=key(cfg))
                        if absent(confirm):return confirm
                        if advances(seen.get(key(confirm),{})):
                            cap=dict(cfg,full_context=True)
                            if absent(cap):return cap
                            if valid_capacity(seen,cap):best=cfg
            tracer=P/'build/dispatch_trace.so'
            if tracer.exists():
                for cfg in models:
                    if not cfg.get('input_mode') or cfg.get('draft_vocab'):continue
                    report=seen.get(key(cfg),{})
                    if report.get('input_checks')!=40 or report.get('error'):continue
                    diagnostic=dict(cfg,dispatch_probe=hashlib.sha256(tracer.read_bytes()).hexdigest())
                    # Both variants use the same model graph. Preserve
                    # a successful fusion command count across inspector revisions.
                    if cfg['input_mode']=='fusion' and any(
                        {k:v for k,v in item.get('config',{}).items() if k!='graph_inputs'}==diagnostic
                        and item.get('dispatch',{}).get('default',{}).get('exact')
                        for item in seen.values()):continue
                    graph=P/'build/graph_inputs.so'
                    if graph.exists():diagnostic.update(graph_inputs=hashlib.sha256(graph.read_bytes()).hexdigest())
                    if absent(diagnostic):return diagnostic
            return tune_verified(best,seen)

def valid_capacity(seen,check):
    probe=seen.get(key(check),{})
    c=probe.get('capacity',{})
    return (not probe.get('error') and probe.get('config')==check
            and c.get('slot')==131072 and c.get('sent')==131008
            and all(c.get(k) is True for k in ('capacity_ok','retrieved','runtime_verified')))

def tune_verified(anchor,seen):
    # Coordinate search. Keep the two-device backend fixed. Cap proposal
    # width at 11 so every verifier block fits the 12-row expert kernel.
    # Submission policy controls command lists inside one request only.
    controls=[('submission',('deferred','compute_copy'))] if anchor.get('token_pack') else []
    vocab=P/'build/vocab.so'
    if anchor.get('dense_down') and anchor.get('head_q4') and vocab.exists():
        # Search upward first. Only shrink further when the small head
        # preserves all baseline responses on the initial screen.
        digest=hashlib.sha256(vocab.read_bytes()).hexdigest()
        small=seen.get(key(dict(anchor,draft_vocab=65536,vocab_sha=digest)),{})
        sizes=(65536,131072,196608)
        if small.get('score',{}).get('parity'):sizes+=(32768,16384)
        controls.insert(0,('draft_vocab',sizes))
    if anchor.get('dense_down') and anchor.get('head_q4') and anchor.get('burst'):
        controls.extend([('early',(.35,.55,.75)),('burst',(.99,.95))])
    for axis,values in controls+[('depth',(7,11)),('streak',(4,8,6)),('survival',(.95,.995,.98)),
                        ('burst',(.999999,.99999)),('threads',(4,8,6))]:
        best=anchor
        for value in values:
            cfg=dict(anchor,**{axis:value})
            if axis=='draft_vocab':cfg['vocab_sha']=digest
            if cfg==anchor:continue
            trial=key(cfg)
            if trial not in seen and not (P/'trials'/trial).exists():return cfg
            if floor(seen.get(trial,{}))<=1.01*floor(seen[key(best)]):continue
            audit=dict(cfg,stability=True)
            if key(audit) not in seen and not (P/'trials'/key(audit)).exists():return audit
            stats=seen.get(key(audit),{}).get('quality',{}).get('candidate',{})
            if set(stats)=={'original','fixed'} and all(v['passed']==v['n']==15 for v in stats.values()):
                confirm=dict(cfg,confirmation=trial)
                if key(confirm) not in seen and not (P/'trials'/key(confirm)).exists():return confirm
                if floor(seen.get(key(confirm),{}))>1.01*floor(seen[key(best)]):
                    best=cfg
        if best!=anchor:
            check=dict(best,full_context=True)
            if key(check) not in seen and not (P/'trials'/key(check)).exists():return check
            if valid_capacity(seen,check):anchor=best

FINAL_REPS=20

def reliable(report):
    # Three two-turn workloads, both generated and fixed call IDs.
    return set(report)=={'original','fixed'} and all(
        arm.get('passed')==arm.get('n')==3*FINAL_REPS and
        set(arm.get('cases',{}))=={'chores','schedule','delivery'} and
        all(case.get('passed')==FINAL_REPS and case.get('extra_calls')==0
            for case in arm['cases'].values()) for arm in report.values())

def deterministic_trials(seen,digest):
    """Revisit faster kernels only after the pull control passes the extended audit."""
    for parent in ('0a6feeb0e45c','58e89e852b1e','404ef948461e','af8fb8fde8a6'):
        if parent not in seen:continue
        test=dict(seen[parent]['config'],deterministic=digest)
        if parent=='58e89e852b1e':
            # Cross the joint residual + weighted reduction backend with
            # the draft-only vocabulary already screened on both kernels.
            donor=seen.get('af8fb8fde8a6',{}).get('config',{})
            if donor.get('draft_vocab')!=131072 or not donor.get('vocab_sha'):continue
            test.update(draft_vocab=donor['draft_vocab'],vocab_sha=donor['vocab_sha'])
        audit=dict(test,stability=True,audit_reps=FINAL_REPS)
        for trial in (test,audit):
            row=seen.get(key(trial))
            if row is None:
                if not (P/'trials'/key(trial)).exists():return trial
                return
            if row.get('error') or (trial==test and not floor(row)):break
        audit_row=seen.get(key(audit),{})
        passed=(floor(seen[key(test)])>0 and not audit_row.get('error')
                and reliable(audit_row.get('quality',{}).get('candidate',{})))
        if parent=='0a6feeb0e45c' and not passed:return
        if passed and (parent=='0a6feeb0e45c' or floor(seen[key(test)])>floor(seen['0a6feeb0e45c'])):
            cap=dict(test,full_context=True)
            if key(cap) not in seen and not (P/'trials'/key(cap)).exists():return cap
            if parent=='0a6feeb0e45c' and not valid_capacity(seen,cap):return

            if parent=='58e89e852b1e' and valid_capacity(seen,cap):
                candidate=post_trials(seen,test)
                if candidate:return candidate

def post_trials(seen,base):
    """Compare Q6 reads on exactly the audited weighted residual stack."""
    reference=floor(seen[key(base)])
    probe=dict(base,process_clock=True)
    if (P/'build/process_clock.so').exists() and key(probe) not in seen:
        if not (P/'trials'/key(probe)).exists():return probe
        return
    for mode in ('ahead','blocksteps','four'):
        lib=backend_path(dict(post_mode=mode))
        if not lib.is_file():continue
        cfg=dict(base,post_mode=mode,ffn_sha=hashlib.sha256(lib.read_bytes()).hexdigest())
        # Four changes the blocksteps epilogue. Require an improvement
        # over the lower of two matching, audited blocksteps runs.
        if mode=='four':
            path=backend_path(dict(post_mode='blocksteps'))
            if path.exists():
                parent=dict(base,post_mode='blocksteps',ffn_sha=hashlib.sha256(path.read_bytes()).hexdigest())
                probe=dict(parent,full_context=True)
                if valid_capacity(seen,probe):
                    restart=dict(parent,restart_of=key(parent))
                    reference=max(reference,min(floor(seen.get(key(c),{})) for c in (parent,restart)))
        for trial in (cfg,dict(cfg,stability=True,audit_reps=FINAL_REPS),
                      dict(cfg,restart_of=key(cfg)),dict(cfg,full_context=True)):
            row=seen.get(key(trial))
            if row is None:
                if not (P/'trials'/key(trial)).exists():return trial
                return
            if row.get('error'):break
            if trial.get('stability'):
                if not reliable(row.get('quality',{}).get('candidate',{})):break
            elif not trial.get('full_context') and floor(row)<=reference:break

def validation_state(seen):
    """A passing timing run needs an independent full-window run of the same build."""
    pending=None
    for trial,r in seen.items():
        if not r.get('passed') or r.get('error') or trial!=key(r['config']):continue
        if r['config'].get('confirmation') or not reliable(r.get('repeatability',{})):continue
        restart=dict(r['config'],confirmation=trial)
        rerun=seen.get(key(restart))
        if rerun is None:
            if not (P/'trials'/key(restart)).exists():pending=restart
            continue
        if rerun.get('config')!=restart or not rerun.get('passed') or rerun.get('error'):continue
        if not reliable(rerun.get('repeatability',{})):continue
        check=dict(r['config'],full_context=True)
        probe=seen.get(key(check))
        if probe is None:
            if not (P/'trials'/key(check)).exists():pending=check
            continue
        if valid_capacity(seen,check):
            return trial,None
    return None,pending

def confirmed_floor(seen,cfg):
    """Use only independent restart, audit and long-context survivors as parents."""
    original=seen.get(key(cfg),{})
    reboot=seen.get(key(dict(cfg,restart_of=key(cfg))),{})
    audit=seen.get(key(dict(cfg,stability=True,audit_reps=FINAL_REPS)),{})
    if audit.get('error') or not reliable(audit.get('quality',{}).get('candidate',{})):return 0
    if not valid_capacity(seen,dict(cfg,full_context=True)):return 0
    return min(floor(original),floor(reboot))

def streak_bracket(base,seen):
    # Shorten the history required for 3->7 extension. The cumulative
    # MTP confidence thresholds and every target-side check stay fixed.
    assert base['streak']==6
    mid=dict(base,streak=3)
    yield mid
    r=seen.get(key(mid))
    if not r or r.get('error'):return
    edge=dict(base,streak=1 if floor(r)>0 else 5)
    yield edge
    second=seen.get(key(edge))
    if second and not second.get('error') and bool(floor(r))!=bool(floor(second)):
        yield dict(base,streak=(mid['streak']+edge['streak'])//2)

def attention_partitions(base,seen,digest):
    direct=dict(base,q8split=digest,attn_parts=4,attn_direct=True)
    yield direct
    read=confirmed_floor(seen,direct)>confirmed_floor(seen,base)
    for parts in (3,5):
        yield dict(direct,attn_parts=parts,attn_direct=read)

def draft_bracket(base, seen):
    # 65536 drifted with an older backend. Bisect toward the verified
    # 131072-row prefix using only parity on the current backend.
    assert base['draft_vocab']==131072
    mid=dict(base,draft_vocab=98304)
    yield mid
    row=seen.get(key(mid))
    if not row or row.get('error'):return
    yield dict(base,draft_vocab=81920 if floor(row)>0 else 114688)

def combine_prefix(base,seen,donor):
    # Test one interaction after both prefix trials have run. Favor
    # faster text when the workflow floor stayed within 1% of control.
    if not donor or not donor.get('ladder'):return
    rows=list(draft_bracket(base,seen))
    if len(rows)!=2 or any(key(x) not in seen for x in rows):return
    control=seen[key(base)]
    short=[x for x in rows if floor(seen[key(x)])>=.99*floor(control)
           and seen[key(x)]['repeat']['geomean']>control['repeat']['geomean']]
    if not short:return
    best=max(short,key=lambda x:seen[key(x)]['repeat']['geomean'])
    return dict(best,**{k:donor[k] for k in ('burst','survival','second','ladder')})

def complementary_draft(seen,options,base):
    """Explore near-ties on global speed only when both tool runs improved."""
    control=confirmed_floor(seen,base)
    if control<=0:return None
    ref=seen[key(base)]['agent']['floor']
    candidates=[]
    for cfg in options:
        if not cfg.get('ladder') or cfg.get('replay_gather'):continue
        screen=seen.get(key(cfg),{})
        restart=seen.get(key(dict(cfg,restart_of=key(cfg))),{})
        if min(floor(screen),floor(restart))<control*.99:continue
        audit=seen.get(key(dict(cfg,stability=True,audit_reps=FINAL_REPS)),{})
        if audit.get('error') or not reliable(audit.get('quality',{}).get('candidate',{})):continue
        speed=min(screen['agent']['floor'],restart['agent']['floor'])
        if speed>ref:candidates.append((speed,cfg))
    return max(candidates,key=lambda x:x[0])[1] if candidates else None

def split_prompt_trials(seen,parent,digest):
    first=dict(parent,split_prompt=48,ffn_sha=digest)
    yield first
    r=seen.get(key(first),{})
    if not floor(r):return
    share=r['prompt_partitions']['large']['fraction']
    # Balance the number of output rows, accounting for peer return traffic.
    yield dict(first,split_prompt=24 if share>=.45 else 80)

def ladder_trials(seen,base,digest,previous=None):
    # Scan log-spaced confidence deficits. On divergence narrow the
    # range toward the original threshold, leaving the second gate fixed.
    for entry in (.95,.995,.9995,.99995,.99999):
        cfg=dict(base,burst=entry,survival=min(entry,.98),ladder=digest,second=.85)
        if previous and previous!=base:
            prior=dict(previous,burst=entry,survival=min(entry,.98),ladder=digest,second=.85)
            # Avoid repeating known text divergence on the unchanged decode path.
            if seen.get(key(prior),{}).get('score',{}).get('parity') is False:continue
        yield cfg
        row=seen.get(key(cfg),{})
        if not row or row.get('error'):return
        if floor(row)>0:
            for second in (.6,.97):
                yield dict(cfg,second=second)
            return

def choose():
    seen={p.parent.name:json.loads(p.read_text()) for p in P.glob('trials/*/result.json')}
    winner,pending=validation_state(seen)
    if winner or pending:return pending
    profile=P/'build/profile.so'
    anchor='fc1b9b6b0121'
    if profile.exists() and anchor in seen and valid_capacity(seen,dict(seen[anchor]['config'],full_context=True)):
        probe=dict(seen[anchor]['config'],hot_trace=True,timeline=3,
                   profiler=hashlib.sha256(profile.read_bytes()).hexdigest())
        if key(probe) not in seen and not (P/'trials'/key(probe)).exists():return probe
        reduce=P/'build/q8reduce.so'
        stagger=backend_path(dict(stagger=True))
        variants=[]
        if reduce.exists() and seen.get(key(probe),{}).get('exclusive_us'):
            test=dict(seen[anchor]['config'],parallel_reduce=True,
                      q8split=hashlib.sha256(reduce.read_bytes()).hexdigest())
            variants.append(test)
        if stagger.exists():
            variants.append(dict(seen[anchor]['config'],stagger=True,
                                 ffn_sha=hashlib.sha256(stagger.read_bytes()).hexdigest()))
        prompt=backend_path(dict(prompt_q6=True))
        if prompt.exists():
            variants.append(dict(seen[anchor]['config'],prompt_q6=True,
                                 ffn_sha=hashlib.sha256(prompt.read_bytes()).hexdigest()))
        pack=backend_path(dict(prompt_pack=True))
        if pack.exists():
            variants.append(dict(seen[anchor]['config'],prompt_q6=True,prompt_pack=True,
                                 ffn_sha=hashlib.sha256(pack.read_bytes()).hexdigest()))
        dense=backend_path(dict(dense_prompt=True))
        if dense.exists() and '58d22e696e4c' in seen and valid_capacity(seen,dict(seen['58d22e696e4c']['config'],full_context=True)):
            variants.append(dict(seen['58d22e696e4c']['config'],dense_prompt=True,
                                 ffn_sha=hashlib.sha256(dense.read_bytes()).hexdigest()))
        fold=backend_path(dict(foldbias=True))
        compact=seen.get('1e8049bebd42',{}).get('config')
        if fold.exists() and compact and confirmed_floor(seen,compact):
            variants.append(dict(compact,foldbias=True,post_mode='foldbias',
                                 ffn_sha=hashlib.sha256(fold.read_bytes()).hexdigest()))
        head=P/'build/headsplit.so'
        packing_parent=compact
        if head.exists() and compact and confirmed_floor(seen,compact):
            # Repeat the fastest split after deterministic reduction and packed prompts.
            digest=hashlib.sha256(head.read_bytes()).hexdigest()
            split_head=dict(compact,head_rows=93120,head_sha=digest)
            variants.append(split_head)
            if confirmed_floor(seen,split_head)>confirmed_floor(seen,compact):
                packing_parent=split_head
        transpose=backend_path(dict(transpose_prompt=True))
        if transpose.exists() and packing_parent and confirmed_floor(seen,packing_parent):
            variants.append(dict(packing_parent,transpose_prompt=True,
                                 ffn_sha=hashlib.sha256(transpose.read_bytes()).hexdigest()))
        for mode in ('dualpack','localpack'):
            path=backend_path(dict(input_mode=mode))
            if path.exists() and packing_parent and confirmed_floor(seen,packing_parent):
                variants.append(dict(packing_parent,input_mode=mode,
                                     ffn_sha=hashlib.sha256(path.read_bytes()).hexdigest()))
        # Decouple entry into a long draft from the continuation threshold.
        # Unlike a global streak relaxation, this still gates every extension.
        variants.append(dict(seen[anchor]['config'],burst=.85,survival=.65))
        ladder=P/'build/ladder/libllama-common.so.1'
        if ladder.exists():
            old=seen[anchor]['config']
            parents=[old]+[cfg for cfg in variants if cfg.get('prompt_q6') and not cfg.get('foldbias')]
            parent=max(parents,key=lambda cfg:confirmed_floor(seen,cfg))
            variants.extend(ladder_trials(seen,parent,hashlib.sha256(ladder.read_bytes()).hexdigest(),old))
        split=backend_path(dict(split_prompt=48))
        if split.exists() and packing_parent and confirmed_floor(seen,packing_parent):
            # Complete any active drafting validation before the prefill sweep.
            deferred=[c for c in variants if c.get('second')==.97 and key(c) not in seen]
            variants=[c for c in variants if c not in deferred]
            # Hold the prefill control fixed once tested. A change of
            # draft continuation does not change the prompt partition.
            split_base=packing_parent
            variants.extend(split_prompt_trials(seen,split_base,hashlib.sha256(split.read_bytes()).hexdigest()))
            variants.extend(deferred)
        gather=backend_path(dict(replay_gather=True))
        if gather.exists() and packing_parent and confirmed_floor(seen,packing_parent):
            gather_base=max([packing_parent]+[c for c in variants if c.get('ladder')],
                            key=lambda c:confirmed_floor(seen,c))
            snapshot=dict(gather_base,replay_gather=True,
                          ffn_sha=hashlib.sha256(gather.read_bytes()).hexdigest())
            variants.append(snapshot)
            draft=complementary_draft(seen,variants,gather_base)
            if draft and draft!=gather_base and floor(seen.get(key(snapshot),{}))>0:
                variants.append(dict(draft,replay_gather=True,ffn_sha=snapshot['ffn_sha']))
            conv=backend_path(dict(replay_conv=True))
            if conv.exists() and confirmed_floor(seen,snapshot):
                variants.append(dict(snapshot,replay_conv=True,
                                     ffn_sha=hashlib.sha256(conv.read_bytes()).hexdigest()))
                rolling=backend_path(dict(rolling_conv=True))
                if rolling.exists():
                    rolling_base=dict(snapshot,replay_conv=True,rolling_conv=True,
                                      ffn_sha=hashlib.sha256(rolling.read_bytes()).hexdigest())
                    variants.append(rolling_base)
                    if confirmed_floor(seen,rolling_base):
                        variants.extend(draft_bracket(rolling_base,seen))
                        crossed=combine_prefix(rolling_base,seen,draft)
                        if crossed:variants.append(crossed)
                        window=backend_path(dict(replay_window=True))
                        if crossed and confirmed_floor(seen,crossed) and window.exists():
                            win=dict(crossed,replay_window=True,
                                     ffn_sha=hashlib.sha256(window.read_bytes()).hexdigest())
                            variants.append(win)
                            gate_parent=max((crossed,win),key=lambda cfg:confirmed_floor(seen,cfg))
                            gate=backend_path(dict(gate_parent,replay_gate=True))
                            if gate.exists():
                                gated=dict(gate_parent,replay_gate=True,
                                           ffn_sha=hashlib.sha256(gate.read_bytes()).hexdigest())
                                variants.append(gated)
                                bal=P/'build/q8balance.so'
                                if bal.exists() and confirmed_floor(seen,gated):
                                    parts=list(attention_partitions(gated,seen,hashlib.sha256(bal.read_bytes()).hexdigest()))
                                    dep=P/'build/q8dep.so'
                                    if dep.exists() and seen.get(key(parts[0]),{}).get('error'):
                                        parts.append(dict(parts[0],attn_dependency=True,
                                                          q8split=hashlib.sha256(dep.read_bytes()).hexdigest()))
                                    variants.extend(parts)
                                if confirmed_floor(seen,gated):
                                    streaks=list(streak_bracket(gated,seen))
                                    variants.extend(streaks)
                                    fit=P/'build/draft-head-fit.json'
                                    if fit.exists() and fit.with_suffix('.gguf').exists():
                                        parent_fit=max([gated]+streaks,key=lambda cfg:confirmed_floor(seen,cfg))
                                        variants.append(dict(parent_fit,fit_head=json.loads(fit.read_text())['sha256']))
                    joint=backend_path(dict(jointql=True))
                    if joint.exists() and confirmed_floor(seen,rolling_base):
                        variants.append(dict(rolling_base,jointql=True,
                                             ffn_sha=hashlib.sha256(joint.read_bytes()).hexdigest()))
        rb_parent=seen.get('fa3b07121688',{}).get('config')
        if rb_parent and confirmed_floor(seen,rb_parent) and (P/'build/readback.so').exists():
            import readback
            probe=dict(rb_parent,readback_probe=readback.digest())
            variants.append(probe)
            if seen.get(key(probe),{}).get('readback'):
                variants.append(dict(probe,device_sample=True))
        short_lib=P/'build/q8short.so'
        if rb_parent and confirmed_floor(seen,rb_parent) and short_lib.exists():
            short_digest=hashlib.sha256(short_lib.read_bytes()).hexdigest()
            short_trials=[dict(rb_parent,short_split=True,early=cut,q8split=short_digest)
                          for cut in (.35,.30)]
            variants.extend(short_trials)
            short_head=P/'build/headshort.so'
            if short_head.exists() and all(key(c) in seen for c in short_trials):
                short_parent=max(short_trials,key=lambda c:floor(seen[key(c)]))
                if floor(seen[key(short_parent)]):
                    variants.append(dict(short_parent,short_head=True,
                        head_sha=hashlib.sha256(short_head.read_bytes()).hexdigest()))
        if rb_parent and confirmed_floor(seen,rb_parent) and (P/'build/process_clock.so').exists():
            import round_budget
            variants.append(dict(rb_parent,process_clock=True,round_budget=round_budget.digest()))
        layout=backend_path(dict(layout_mode=1))
        if rb_parent and confirmed_floor(seen,rb_parent) and layout.exists():
            layout_sha=hashlib.sha256(layout.read_bytes()).hexdigest()
            variants.extend(dict(rb_parent,layout_mode=mode,ffn_sha=layout_sha) for mode in (1,2,3))
        stage_parent=seen.get('f656a21a105e',{}).get('config')
        stage=backend_path(dict(route_stage=True))
        if stage_parent and confirmed_floor(seen,stage_parent) and stage.exists():
            variants.append(dict(stage_parent,route_stage=True,ffn_sha=hashlib.sha256(stage.read_bytes()).hexdigest()))
        clear=backend_path(dict(route_clear=True))
        if stage_parent and confirmed_floor(seen,stage_parent) and clear.exists():
            variants.append(dict(stage_parent,route_clear=True,ffn_sha=hashlib.sha256(clear.read_bytes()).hexdigest()))
        clock=backend_path(dict(expert_clock=True))
        if stage_parent and confirmed_floor(seen,stage_parent) and clock.exists():
            import expert_report
            variants.append(dict(stage_parent,expert_clock=expert_report.digest(),
                                 ffn_sha=hashlib.sha256(clock.read_bytes()).hexdigest()))
        sweep=seen.get('acd73b485766',{}).get('expert_report',{})
        if stage_parent and confirmed_floor(seen,stage_parent) and sweep.get('exact'):
            # Refine between the balanced setting and onset of rising join cost.
            variants.append(dict(stage_parent,quota=52))
        calibration=P/'build/calibrate/libllama-common.so.1'
        if stage_parent and confirmed_floor(seen,stage_parent) and calibration.exists():
            import draft_calibration
            variants.append(dict(stage_parent,calibrate=draft_calibration.digest(),
                ladder=hashlib.sha256(calibration.read_bytes()).hexdigest()))
        suffix=P/'build/suffix/libllama-common.so.1'
        if stage_parent and confirmed_floor(seen,stage_parent) and suffix.exists():
            digest=hashlib.sha256(suffix.read_bytes()).hexdigest()
            variants.extend(dict(stage_parent,suffix=mode,ladder=digest) for mode in (1,2))
        sustained=P/'build/sustained/libllama-common.so.1'
        if stage_parent and confirmed_floor(seen,stage_parent) and sustained.exists():
            variants.append(dict(stage_parent,suffix=3,ladder=hashlib.sha256(sustained.read_bytes()).hexdigest()))
        longlib=backend_path(dict(long_fusion=1))
        if stage_parent and confirmed_floor(seen,stage_parent) and longlib.exists():
            digest=hashlib.sha256(longlib.read_bytes()).hexdigest()
            variants.extend(dict(stage_parent,long_fusion=m,ffn_sha=digest) for m in (1,2,3))
        reclib=backend_path(dict(gdn_cols=2))
        if stage_parent and confirmed_floor(seen,stage_parent) and reclib.exists():
            digest=hashlib.sha256(reclib.read_bytes()).hexdigest()
            variants.extend(dict(stage_parent,gdn_cols=m,ffn_sha=digest) for m in (2,8))
        fitlib=P/'build/learned-stop/libllama-common.so.1'
        if stage_parent and confirmed_floor(seen,stage_parent) and all(x.exists() for x in (fitlib,short_lib,P/'build/headshort.so')):
            learned=dict(stage_parent,learned_stop=True,short_split=True,short_head=True,
                         q8split=hashlib.sha256(short_lib.read_bytes()).hexdigest(),
                         head_sha=hashlib.sha256((P/'build/headshort.so').read_bytes()).hexdigest(),
                         ladder=hashlib.sha256(fitlib.read_bytes()).hexdigest())
            variants.extend(dict(learned,early=cut) for cut in (.14,.10,.18))
            crossover=P/'build/learned-reuse/libllama-common.so.1'
            stop_parent=dict(learned,early=.10)
            if confirmed_floor(seen,stop_parent) and crossover.exists() and longlib.exists():
                variants.append(dict(stop_parent,suffix=3,long_fusion=3,combined_stop=True,
                                     ffn_sha=hashlib.sha256(longlib.read_bytes()).hexdigest(),
                                     ladder=hashlib.sha256(crossover.read_bytes()).hexdigest()))
        middle_parent=seen.get('d363387b0351',{}).get('config')
        middle_libs=[P/'build'/file for file in ('middle/libllama-common.so.1','q8middle.so','headmiddle.so')]
        if middle_parent and confirmed_floor(seen,middle_parent) and all(f.exists() for f in middle_libs):
            hashes=dict(zip(('ladder','q8split','head_sha'),[hashlib.sha256(f.read_bytes()).hexdigest() for f in middle_libs]))
            variants.extend(dict(middle_parent,middle=cut,**hashes) for cut in (.98,.90,.995))
        shared_lib=backend_path(dict(shared_gate=1))
        if middle_parent and confirmed_floor(seen,middle_parent) and shared_lib.exists():
            digest=hashlib.sha256(shared_lib.read_bytes()).hexdigest()
            variants.append(dict(middle_parent,shared_gate=1,ffn_sha=digest))
        merge_parent=seen.get('af7a475586ae',{}).get('config')
        rounded_lib=backend_path(dict(shared_round=True))
        if merge_parent and confirmed_floor(seen,merge_parent) and rounded_lib.exists():
            digest=hashlib.sha256(rounded_lib.read_bytes()).hexdigest()
            variants.extend(dict(merge_parent,shared_round=True,shared_gate=m,ffn_sha=digest) for m in (2,3))
        sample_parent=seen.get('632667e2b11e',{}).get('config')
        sample_lib=backend_path(dict(stage_sample=True))
        if sample_parent and confirmed_floor(seen,sample_parent) and sample_lib.exists():
            import stage_sample
            variants.append(dict(sample_parent,stage_sample=stage_sample.digest(),process_clock=True,
                                 ffn_sha=hashlib.sha256(sample_lib.read_bytes()).hexdigest()))
        short_expert_lib=backend_path(dict(short_expert=1))
        if sample_parent and confirmed_floor(seen,sample_parent) and short_expert_lib.exists():
            digest=hashlib.sha256(short_expert_lib.read_bytes()).hexdigest()
            variants.extend(dict(sample_parent,short_expert=m,ffn_sha=digest) for m in (1,2))
        import worker_canary
        worker_parent=seen.get('cc2733dcd4a0',{}).get('config')
        flat=backend_path(dict(flat_prompt=True))
        if worker_parent and confirmed_floor(seen,worker_parent) and flat.is_file():
            variants.insert(0,dict(worker_parent,flat_prompt=True,ffn_sha=hashlib.sha256(flat.read_bytes()).hexdigest()))
        continuation=P/'build/extension/libllama-common.so.1'
        if worker_parent and confirmed_floor(seen,worker_parent) and continuation.exists():
            variants.insert(0,dict(worker_parent,extension=True,ladder=hashlib.sha256(continuation.read_bytes()).hexdigest()))
            route_lib=backend_path(dict(route_consistent=True))
            if route_lib.is_file():
                variants.insert(0,dict(variants[0],route_consistent=True,ffn_sha=hashlib.sha256(route_lib.read_bytes()).hexdigest()))
                wider=backend_path(dict(route_wide=True))
                if wider.is_file():
                    variants.insert(0,dict(variants[0],route_wide=True,ffn_sha=hashlib.sha256(wider.read_bytes()).hexdigest()))
                    selective=P/'build/selective/libllama-common.so.1'
                    if selective.is_file():
                        variants.insert(0,dict(variants[0],selective=True,ladder=hashlib.sha256(selective.read_bytes()).hexdigest()))
                        selected=variants[0]
                        row=seen.get(key(selected),{})
                        if floor(row)>0:
                            prefix=dict(selected,draft_vocab=65536)
                            variants.insert(1,prefix)
                            if key(prefix) in seen:
                                variants.insert(2,dict(selected,draft_vocab=49152 if floor(seen[key(prefix)])>floor(row) else 81920))
        tiled,headtile=(P/'build'/n for n in ('q8tile.so','headtile.so'))
        if worker_parent and confirmed_floor(seen,worker_parent) and tiled.exists() and headtile.exists():
            variants.insert(0,dict(worker_parent,scale_tile=True,q8split=hashlib.sha256(tiled.read_bytes()).hexdigest(),
                                  head_sha=hashlib.sha256(headtile.read_bytes()).hexdigest()))
        peer_lib=backend_path(dict(peer_rows=True))
        if worker_parent and confirmed_floor(seen,worker_parent) and peer_lib.is_file():
            variants.insert(0,dict(worker_parent,peer_rows=True,ffn_sha=hashlib.sha256(peer_lib.read_bytes()).hexdigest()))
        if worker_parent and confirmed_floor(seen,worker_parent) and worker_canary.shim.exists():
            variants.append(dict(worker_parent,worker_canary=worker_canary.digest()))
        output_lib=P/'build/q8out.so'
        if rb_parent and confirmed_floor(seen,rb_parent) and output_lib.exists():
            variants.append(dict(rb_parent,q8out=hashlib.sha256(output_lib.read_bytes()).hexdigest()))
            local_output=P/'build/q8localout.so'
            if local_output.exists():
                variants.append(dict(rb_parent,output_local=True,
                                     q8out=hashlib.sha256(local_output.read_bytes()).hexdigest()))
        for test in variants:
            target=floor(seen[anchor])
            if test.get('layout_mode') and test.get('quota')==52:
                target=max(target,confirmed_floor(seen,stage_parent))
            if test.get('flat_prompt') or test.get('extension') or test.get('scale_tile') or test.get('peer_rows'):
                target=max(target,confirmed_floor(seen,worker_parent))
            if test.get('short_expert'):
                target=max(target,confirmed_floor(seen,sample_parent))
                if test['short_expert']==2:target=max(target,confirmed_floor(seen,dict(test,short_expert=1)))
            if test.get('shared_round'):
                target=max(target,confirmed_floor(seen,merge_parent))
            if test.get('shared_gate'):
                target=max(target,confirmed_floor(seen,middle_parent))
                for previous in range(1,test['shared_gate']):
                    target=max(target,confirmed_floor(seen,dict(test,shared_gate=previous)))
            if test.get('middle'):
                target=max(target,confirmed_floor(seen,middle_parent))
                for previous in (.98,.90,.995):
                    if previous==test['middle']:break
                    target=max(target,confirmed_floor(seen,dict(test,middle=previous)))
            if test.get('combined_stop'):
                target=max(target,*(confirmed_floor(seen,dict(learned,early=c)) for c in (.14,.10,.18)))
            if test.get('learned_stop'):
                target=max(target,confirmed_floor(seen,stage_parent))
                for previous in (.14,.10,.18):
                    if test['early']==previous:break
                    target=max(target,confirmed_floor(seen,dict(test,early=previous)))
            if test.get('gdn_cols'):
                target=max(target,confirmed_floor(seen,stage_parent))
                if test['gdn_cols']==8:
                    target=max(target,confirmed_floor(seen,dict(test,gdn_cols=2)))
            if test.get('long_fusion'):
                target=max(target,confirmed_floor(seen,stage_parent))
                for earlier in range(1,test['long_fusion']):
                    target=max(target,confirmed_floor(seen,dict(test,long_fusion=earlier)))
            if test.get('suffix') or test.get('route_stage') or test.get('route_clear'):
                target=max(target,confirmed_floor(seen,stage_parent))
            if test.get('q8out') or test.get('layout_mode'):
                target=max(target,confirmed_floor(seen,rb_parent))
            if test.get('layout_mode'):
                for earlier in range(1,test['layout_mode']):
                    target=max(target,confirmed_floor(seen,dict(test,layout_mode=earlier)))
            if test.get('rolling_conv') and test.get('draft_vocab')!=131072:
                for candidate in draft_bracket(rolling_base,seen):
                    if candidate==test:break
                    target=max(target,confirmed_floor(seen,candidate))
                target=max(target,confirmed_floor(seen,rolling_base))
            if test.get('replay_gate') and test['streak']!=6:
                target=max(target,confirmed_floor(seen,gated))
                for candidate in streaks:
                    if candidate==test:break
                    target=max(target,confirmed_floor(seen,candidate))
            if test.get('short_split') and test.get('ladder'):
                target=max(target,confirmed_floor(seen,rb_parent))
            if test.get('fit_head'):
                target=max(target,confirmed_floor(seen,parent_fit))
            if test.get('attn_parts'):
                target=max(target,confirmed_floor(seen,gated))
                for previous in parts:
                    if previous==test:break
                    target=max(target,confirmed_floor(seen,previous))
            if test.get('replay_gate'):
                target=max(target,confirmed_floor(seen,gate_parent))
            if test.get('replay_window'):
                target=max(target,confirmed_floor(seen,crossed))
            if test.get('jointql'):
                target=max(target,confirmed_floor(seen,rolling_base))
            if test.get('rolling_conv'):
                target=max(target,confirmed_floor(seen,dict(snapshot,replay_conv=True,
                                  ffn_sha=hashlib.sha256(conv.read_bytes()).hexdigest())))
            if test.get('replay_gather'):
                target=max(target,confirmed_floor(seen,gather_base))
                if test!=snapshot:target=max(target,confirmed_floor(seen,snapshot))
            if test.get('prompt_pack') or test.get('ladder'):
                control=seen.get('f28ce374421d')
                if control and valid_capacity(seen,dict(control['config'],full_context=True)):
                    target=max(target,min(floor(control),floor(seen.get('5f583e1e92d7',{}))))
            if test.get('dense_prompt'):
                target=max(target,min(floor(seen['58d22e696e4c']),floor(seen.get('ba9b1ef5a49b',{}))))
            if test.get('foldbias') or test.get('head_rows'):
                target=max(target,confirmed_floor(seen,compact))
            if test.get('transpose_prompt') or test.get('input_mode') in ('dualpack','localpack'):
                target=max(target,confirmed_floor(seen,packing_parent))
            if test.get('split_prompt'):
                target=max(target,confirmed_floor(seen,split_base))
            if test.get('ladder'):
                target=max(target,confirmed_floor(seen,parent))
            for trial in (test,dict(test,stability=True,audit_reps=FINAL_REPS),
                          dict(test,restart_of=key(test)),dict(test,full_context=True)):
                row=seen.get(key(trial))
                if row is None:
                    if not (P/'trials'/key(trial)).exists():return trial
                    break
                if row.get('error'):break
                if trial.get('stability'):
                    if not reliable(row.get('quality',{}).get('candidate',{})):break
                elif not trial.get('full_context') and floor(row)<=target:break
    stop=P/'build/stop_trace.so'
    if stop.exists():
        digest=hashlib.sha256(stop.read_bytes()+(P/'stop_trace.py').read_bytes()).hexdigest()
        for parent in ('af8fb8fde8a6','0a6feeb0e45c'):
            if parent not in seen:continue
            cfg=dict(seen[parent]['config'],stop_probe=digest,stop_source=parent)
            if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
        inp=P/'build/input_probe.so'
        if inp.exists() and '0a6feeb0e45c' in seen:
            parent='0a6feeb0e45c'
            cfg=dict(seen[parent]['config'],stop_probe=digest,stop_source=parent,
                     input_probe=hashlib.sha256(inp.read_bytes()+(P/'input_probe.py').read_bytes()).hexdigest())
            if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
        pref=backend_path(dict(prefill_trace=True))
        if pref.exists() and 'd9668165749a' in seen:
            parent='0a6feeb0e45c'
            cfg=dict(seen[parent]['config'],stop_probe=digest,stop_source=parent,
                     prefill_trace=hashlib.sha256((P/'prefill_trace.py').read_bytes()).hexdigest(),
                     ffn_sha=hashlib.sha256(pref.read_bytes()).hexdigest())
            if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
            deterministic=P/'build/deterministic.so'
            if deterministic.exists() and seen.get(key(cfg),{}).get('prefill_trace',{}).get('op')=='MUL_MAT':
                cfg=dict(cfg,deterministic=hashlib.sha256(deterministic.read_bytes()).hexdigest())
                if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
                trace=seen.get(key(cfg),{})
                scores=trace.get('prefill_trace',{}).get('logits',[])
                if not trace.get('error') and len(scores)==3 and len(set(scores))==1:
                    candidate=deterministic_trials(seen,cfg['deterministic'])
                    if candidate:return candidate
    probe=P/'build/rank-trace/libllama-common.so.1'
    if probe.exists() and '146a51f03963' in seen:
        cfg=dict(seen['146a51f03963']['config'],rank_trace=hashlib.sha256(probe.read_bytes()).hexdigest())
        if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
    probe=P/'build/width_probe.so'
    if probe.exists() and '146a51f03963' in seen:
        cfg=dict(seen['146a51f03963']['config'],width_probe=hashlib.sha256(probe.read_bytes()).hexdigest())
        for name in ('head_q4','survival','streak','burst'):cfg.pop(name,None)
        cfg.update(depth=31,match=12,span=31)
        if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
        wider=seen.get('35594f8ca0f1',{})
        if wider.get('dense16_checks')==80:
            cfg.update(wide16=True,ffn='ranked-wide16',ffn_sha=wider['config']['ffn_sha'])
            if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
    probe=P/'build/attn_trace.so'
    if probe.exists() and all(i in seen for i in ('146a51f03963','6644eff745a0')):
        ref=None
        for source in ('146a51f03963','6644eff745a0'):
            a=dict(seen[source]['config'],attn_trace=hashlib.sha256(probe.read_bytes()).hexdigest(),trace_ref=ref)
            if key(a) not in seen and not (P/'trials'/key(a)).exists():return a
            if not seen.get(key(a),{}).get('attention'):break
            ref=key(a)
    for source in ('146a51f03963','6644eff745a0'):
        if source in seen:
            cfg=dict(seen[source]['config'],drift_source=source)
            if key(cfg) not in seen and not (P/'trials'/key(cfg)).exists():return cfg
    # Kernels are screened online in separate processes. Rank whole models
    # only after a verified screen, keeping the reference runtime fixed.
    if 'da1a60ce1393' in seen:
        for lead in (4,2,1):
            probe=pf_screen(lead)
            measurement=seen.get(key(probe))
            if measurement is None:return probe
            model_cfg=dict(seen['da1a60ce1393']['config'],pf=lead)
            if pf_worth_testing(measurement) and key(model_cfg) not in seen:
                return model_cfg
    if 'da1a60ce1393' in seen:
        pending=ffn_frontier(seen) or ranked_frontier(seen) or direct_frontier(seen) or q8_frontier(seen)
        if pending:return pending
    frontier=list(candidates())
    def strongest_evidence(x):
        return x.get('hold',x.get('repeat',x.get('score',{})))
    # Join standalone tool measurements by exact parent configuration.
    tools={key({k:v for k,v in x['config'].items() if k!='agent_only'}):x['agent']
           for x in seen.values() if x['config'].get('agent_only') and 'agent' in x}
    for trial,x in seen.items():
        if trial in tools:x.setdefault('agent',tools[trial])
    def rank(x):
        primary=strongest_evidence(x)['floor']
        agent=x.get('agent',{})
        return ('floor' in agent,min(primary,agent.get('floor',primary)),primary)
    eligible=[x for x in seen.values() if 'error' not in x and not x['config'].get('fuse') and not x['config'].get('ffn') and x.get('agent',{}).get('ok',True) and strongest_evidence(x).get('parity')
              and x.get('score',{}).get('parity') and not x['config'].get('control')]
    if eligible:
        leader=max(eligible,key=lambda r:strongest_evidence(r)['floor'])['config']
        # Explore combinations around a validated improvement before weak seeds.
        winners=[x for x in eligible if x.get('repeat',{}).get('floor',0)>1]
        if winners:
            leader=max(winners,key=rank)['config']
            neighbors=[{**leader,**change} for change in (
                dict(head_q4=1),dict(depth=5),dict(match=16,span=96),dict(depth=2),
                dict(sched=0),dict(xmx=16),dict(depth=4),dict(threads=8))]
            if leader.get('dflash2'):
                neighbors=[{**leader,'depth':n} for n in (3,5,7,4,2,6)]
            if leader.get('compact') and leader.get('head_q4'):
                neighbors=[{**leader,'depth':depth,'survival':cut} for depth,cut in
                           [(7,0.6),(7,0.9),(11,0.75)]]+neighbors
                base={**leader,"depth":11,"survival":0.98,"streak":4}
                # Increase the history requirement after a parity failure. Stop
                # tightening once an exact screen or the maximum is reached.
                while base['streak']<10:
                    test=seen.get(key(base),{})
                    if test.get('score',{}).get('parity') is not False:break
                    base={**base,'streak':base['streak']+2}
                neighbors=[base]+neighbors
                if leader.get('streak',0)>=4:
                    # Hold the parity-preserving extension rule fixed when
                    # measuring changes to the verifier and processor schedule.
                    neighbors=[{**leader,**delta} for delta in (
                        dict(depth=15),dict(threads=8),dict(depth=7),dict(sched=0))]+neighbors
            if leader.get('coalesce'):
                # Avoid repeatedly widening XMX after a large measured tool regression.
                bad={x['config']['xmx'] for x in seen.values() if x['config'].get('coalesce')
                     and 'xmx' in x['config'] and x.get('agent',{}).get('ok')
                     and x['agent']['floor'] < 0.9}
                neighbors=[{**leader,'xmx':limit} for limit in (512,256) if limit not in bad]+neighbors
                if leader.get('reuse_planes'):
                    # Qwen4 has 8 routes x 1024 rows at most, below the device
                    # limit of 256 experts x 64. The unbounded flag is inert.
                    neighbors=[{**leader,'sched':0}]+neighbors
                    # Keep the launch policy fixed when comparing register footprints.
                    anchor={k:v for k,v in leader.items() if k not in ('quad','rows')}
                    shapes=[]
                    for quad in (False,True):
                        for rows in (16,8,32):
                            item=dict(anchor)
                            if quad:item['quad']=True
                            if rows!=16:item['rows']=rows
                            if not leader.get('skinny') and not leader.get('pf'): shapes.append(item)
                    if leader.get('burst'):
                        # Sweep progressively looser confidence thresholds only
                        # while exact verification holds. Try tightening once.
                        thresholds=[]
                        for confidence in (0.9999,0.999,0.995,0.99):
                            test={**leader,'burst':confidence}
                            measured=seen.get(key(test))
                            if measured and (not strongest_evidence(measured).get('parity')
                                             or not measured.get('agent',{}).get('ok')):
                                break
                            thresholds.append(test)
                        thresholds.append({**leader,'burst':0.999999})
                        # PTI on the leader saw 5.44 ms of Q8 matvec at 12
                        # rows. Test at most 8 verifier rows with fixed policy.
                        limits=[{**leader,'depth':n} for n in (7,11)]
                        neighbors=limits+thresholds+sorted(shapes,key=lambda a:a.get('rows')==8)+neighbors
                    else:
                        neighbors=shapes+neighbors
            frontier=neighbors+frontier
        axes=dict(depth=range(1,8),threads=[4,6,8],split=[32,36,38,40],wide=[0,1],conv=[0,1],sched=[0,1])
        if leader['match']:
            axes.update(span=[32,64,96],match=[8,12,16])
        if leader.get('head_q4'):
            axes.update(head_q4=[0])
        for k,opts in axes.items():
            for v in opts:
                if v!=leader.get(k,40 if k=='split' else 1):
                    frontier.append({**leader,k:v})
    def canonical(a):
        return tuple(sorted({**dict(graph=0,sched=a.get('sched',1)&1,split=40,xmx=80,compact=0,head_q4=0),
                             **{k:v for k,v in a.items() if k not in ('retry','sched')}}.items()))
    tried={canonical(x['config']) for x in seen.values() if 'error' not in x}
    return next((a for a in frontier if canonical(a) not in tried and not (P/'trials'/key(a)).exists()),None)
def backend_path(a):
    if a.get('route_wide'):return P/'build/routewide/libggml-sycl.so.1'
    if a.get('route_consistent'):return P/'build/routeconsistent/libggml-sycl.so.1'
    if a.get('row_probe'):return P/'build'/('routetrace' if a.get('route_snapshot') else 'rowtrace')/'libggml-sycl.so.1'
    if a.get('peer_rows'):return P/'build/peerrows/libggml-sycl.so.1'
    if a.get('flat_prompt'):return P/'build/flatprompt/libggml-sycl.so.1'
    if a.get('prompt_sample'):return P/'build/promptsample/libggml-sycl.so.1'
    if a.get('short_expert'):return P/'build/shortexpert/libggml-sycl.so.1'
    if a.get('stage_sample'):return P/'build/stagesample/libggml-sycl.so.1'
    if a.get('shared_round'):return P/'build/sharedround/libggml-sycl.so.1'
    if a.get('shared_gate'):return P/'build/sharedgate/libggml-sycl.so.1'
    if a.get('gdn_cols'):return P/'build/recurrence/libggml-sycl.so.1'
    if a.get('store_writes'):return P/'build/store/libggml-sycl.so.1'
    if a.get('long_fusion'):return P/'build/longfusion/libggml-sycl.so.1'
    if a.get('expert_clock'):return P/'build/expertclock/libggml-sycl.so.1'
    if a.get('route_clear'):return P/'build/routeclear/libggml-sycl.so.1'
    if a.get('route_stage'):return P/'build/routestage/libggml-sycl.so.1'
    if a.get('layout_mode'):return P/'build/layout/libggml-sycl.so.1'
    if a.get('jointql'):return P/'build/post-jointql/libggml-sycl.so.1'
    if a.get('replay_gate'):return P/'build'/('windowgate' if a.get('replay_window') else 'gate')/'libggml-sycl.so.1'
    if a.get('replay_window'):return P/'build/window/libggml-sycl.so.1'
    if a.get('rolling_conv'):return P/'build/rollingconv/libggml-sycl.so.1'
    if a.get('replay_conv'):return P/'build/replayconv/libggml-sycl.so.1'
    if a.get('replay_gather'):return P/'build/replaygather/libggml-sycl.so.1'
    if a.get('split_prompt'):return P/'build/splitprompt/libggml-sycl.so.1'
    if a.get('input_mode') in ('dualpack','localpack'):return P/'build'/a['input_mode']/'libggml-sycl.so.1'
    if a.get('transpose_prompt'):return P/'build/transpose/libggml-sycl.so.1'
    if a.get('foldbias'):return P/'build/post-foldbias/libggml-sycl.so.1'
    if a.get('dense_prompt'):return P/'build/promptdense/libggml-sycl.so.1'
    if a.get('prompt_pack'):return P/'build/promptpack/libggml-sycl.so.1'
    if a.get('prompt_q6'):return P/'build/prompt-q6/libggml-sycl.so.1'
    if a.get('stagger'):return P/'build/stagger/libggml-sycl.so.1'
    if a.get('post_mode'):
        if a['post_mode'] not in ('ahead','blocksteps','four'):raise ValueError('unknown post mode')
        return P/'build'/('post-'+a['post_mode'])/'libggml-sycl.so.1'
    if a.get('prefill_trace'):return P/'build/prefilltrace/libggml-sycl.so.1'
    if a.get('weighted') and a.get('hcpost'):return P/'build/weightedpost/libggml-sycl.so.1'
    if a.get('weighted'):return P/'build/weighted/libggml-sycl.so.1'
    if a.get('hcpost'):return P/'build/hcpost/libggml-sycl.so.1'
    if a.get('input_mode'):
        if a['input_mode'] not in ('fusion','pull'):raise ValueError('unknown input kernel')
        return P/'build'/a['input_mode']/'libggml-sycl.so.1'
    if a.get('wide16'):return P/'build/wide16/libggml-sycl.so.1'
    if a.get('poolmask'):return P/'build/poolmask/libggml-sycl.so.1'
    if a.get('scatter'):return P/'build/scatter/libggml-sycl.so.1'
    if a.get('esimd_mode'):
        if a['esimd_mode'] not in ESIMD_MODES:raise ValueError('invalid ESIMD mode')
        return P/'build'/a['esimd_mode']/'libggml-sycl.so.1'
    if a.get('route_pack'):return P/'build/routepack/libggml-sycl.so.1'
    if a.get('dense_down'):return P/'build/dense/libggml-sycl.so.1'
    if a.get('token_pack'):return P/'build/token/libggml-sycl.so.1'
    if a.get('paired'):return P/'build/pair/libggml-sycl.so.1'
    if a.get('remote_ffn'):return P/'build/remote/libggml-sycl.so.1'
    if a.get('quota'):return P/'build/ranked/libggml-sycl.so.1'
    if a.get('ffn'):return P/'build/ffn/libggml-sycl.so.1'
    rows=a.get('rows',16)
    if rows not in (8,16,32):raise ValueError('invalid row count')
    if a.get('pf'):
        if a['pf'] not in (1,2,4) or rows!=16 or a.get('quad') or a.get('skinny'):
            raise ValueError('invalid prefetch kernel')
        return P/'build'/f"pf{a['pf']}"/'libggml-sycl.so.1'
    if a.get('skinny'):
        if a.get('quad') or rows!=16: raise ValueError('skinny needs original 16-row loop')
        return P/'build'/('skinny_gate' if a.get('gate_only') else 'skinny')/'libggml-sycl.so.1'
    name='quad' if a.get('quad') else 'reuse' if a.get('reuse_planes') else 'narrow'
    return P/'build'/(name+('' if rows==16 else str(rows)))/'libggml-sycl.so.1'

def submission_env(mode):
    if mode=='deferred':
        return dict(UR_L0_USE_IMMEDIATE_COMMANDLISTS='0',UR_L0_V2_FORCE_BATCHED='1')
    if mode=='compute_copy':
        return dict(UR_L0_USE_COPY_ENGINE='0',UR_L0_USE_COPY_ENGINE_FOR_D2D_COPY='0',
                    UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1')
    raise ValueError('unknown submission policy')

def execute(a,d):
    cfg=prod.read_text().split('[cyber-frost')[0]
    assert 'spec-draft-n-max = 3' in cfg and 'spec-type = draft-mtp' in cfg
    split=a.get('split',40)
    cfg=cfg.replace('tensor-split = 40,2',f'tensor-split = {split},{42-split}')
    cfg=cfg.replace('threads = 6',f"threads = {a['threads']}").replace('spec-draft-n-max = 3',f"spec-draft-n-max = {a['depth']}")
    if a.get('unbroken'):
        cfg=cfg.replace('no-context-shift = true','no-context-shift = true\nctx-checkpoints = 0')
    if a.get('tensor'):
        cfg=cfg.replace('split-mode = layer','split-mode = tensor')
    if a['match']:cfg=cfg.replace('spec-type = draft-mtp',f"""spec-type = ngram-simple,draft-mtp
spec-ngram-simple-size-n = {a['match']}
spec-ngram-simple-size-m = {a['span']}""")
    if a.get('dflash2'):
        cfg=cfg.replace('spec-type = draft-mtp','spec-type = draft-dflash2')
        cfg='\n'.join('spec-draft-model = '+str(P/'build/dflash/q8.gguf') if line.startswith('spec-draft-model = ') else line for line in cfg.splitlines())+'\n'
    if a.get('head_q4'):
        path=P/'build/draft-head-q4.gguf'
        if a.get('fit_head'):
            path=P/'build/draft-head-fit.gguf'
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=a['fit_head']:
                    raise RuntimeError('fitted draft head digest mismatch')
        lines=cfg.splitlines()
        assert sum(line.startswith('spec-draft-model = ') for line in lines)==1
        cfg='\n'.join('spec-draft-model = '+str(path) if line.startswith('spec-draft-model = ') else line for line in lines)+'\n'
    extra={}
    if a.get('profile'):
        extra=dict(LD_PRELOAD=str(P/'build/profile.so'),Q4_TRACE=str(d/'kernels.tsv'),
                   ZE_ENABLE_TRACING_LAYER='1',LD_LIBRARY_PATH=str(P/'build')+':'+os.environ['LD_LIBRARY_PATH'])
    if a.get('compact'):
        extra['LD_PRELOAD']=str(P/'build/libllama-common.so.1')
    if a.get('survival'):
        extra.update(LD_PRELOAD=str(P/'build/adaptive/libllama-common.so.1'),Q4_SURVIVAL=str(a['survival']),Q4_STREAK=str(a.get('streak',0)))
    if a.get('early'):
        extra.update(LD_PRELOAD=str(P/'build/early/libllama-common.so.1'),Q4_EARLY=str(a['early']),Q4_TRACE_ACCEPT='1')
    if a.get('burst'):
        extra.update(LD_PRELOAD=str(P/'build/burst/libllama-common.so.1'),Q4_BURST=str(a['burst']),Q4_TRACE_ACCEPT='1')
    if a.get('ladder'):
        lib=P/'build/ladder/libllama-common.so.1'
        if a.get('learned_stop'):
            lib=P/'build/learned-stop/libllama-common.so.1'
        if a.get('suffix'):
            lib=P/'build'/('sustained' if a['suffix']==3 else 'suffix')/'libllama-common.so.1'
            extra.update(Q4_SUFFIX=str(a['suffix']))
            if a.get('combined_stop'):lib=P/'build/learned-reuse/libllama-common.so.1'
        if a.get('middle'):
            lib=P/'build/middle/libllama-common.so.1'
            extra['Q4_MIDDLE']=str(a['middle'])
        if a.get('row_probe'):
            extra.update(Q4_ROW_READY=str(d/'row.ready'),Q4_ROW_ARM=str(d/'row.arm'),Q4_ROW_PATH=str(d/'row.bin'))
        if a.get('carry_probe'):
            lib=P/'build'/('rowcarry' if a.get('row_probe') else 'carry')/'libllama-common.so.1'
            extra.update(Q4_RANK_PATH=str(d/'ranks.txt'),Q4_PROBE_MODE=str(d/'mode'))
        if a.get('extension'):lib=P/'build'/('selective' if a.get('selective') else 'extension')/'libllama-common.so.1'
        if a.get('opportunity'):
            lib=P/'build/opportunity/libllama-common.so.1'
            extra.update(Q4_RANK_PATH=str(d/'ranks.txt'),Q4_EXPLORE=str(d/'explore'))
        if a.get('calibrate'):
            lib=P/'build/calibrate/libllama-common.so.1'
            extra.update(Q4_RANK_PATH=str(d/'ranks.txt'))
        if hashlib.sha256(lib.read_bytes()).hexdigest()!=a['ladder']:raise RuntimeError('ladder library changed')
        extra.update(LD_PRELOAD=str(lib),Q4_SECOND=str(a['second']))
    if a.get('rank_trace'):
        lib=P/'build/rank-trace/libllama-common.so.1'
        if hashlib.sha256(lib.read_bytes()).hexdigest()!=a['rank_trace']:raise RuntimeError('rank library changed')
        extra.update(LD_PRELOAD=str(lib),Q4_RANK_PATH=str(d/'ranks.txt'))
    if a.get('fuse'):
        extra.update(LD_PRELOAD=str(P/'build/fuse/libllama-common.so.1'),Q4_FUSE_FLAG=str(d/'on'),Q4_PHASES='1')
    if a.get('coalesce'):
        prefill=P/'build'/('wide' if a.get('wide_prefill') else 'prefill')/'libllama-server-impl.so'
        extra['LD_PRELOAD']=str(prefill)+':'+extra.get('LD_PRELOAD','')
    if a.get('narrow') or a.get('reuse_planes'):
        kernel=backend_path(a)
        if a.get('ffn_sha') and hashlib.sha256(kernel.read_bytes()).hexdigest()!=a['ffn_sha']:
            raise RuntimeError('private FFN binary changed')
        extra['LD_PRELOAD']=str(kernel)+':'+extra.get('LD_PRELOAD','')
    if a.get('ffn') and a['ffn']!='probe':
        if a.get('short_expert'):extra['Q4_SHORT_EXPERT']=str(a['short_expert'])
        if a.get('shared_gate'):extra['Q4_SHARED_GATE']=str(a['shared_gate'])
        if a.get('long_fusion'):extra['Q4_LONG_FUSION']=str(a['long_fusion'])
        if a.get('store_writes'):extra['Q4_INCLUDE_STATE']=str(a['store_writes']-4)
        if a.get('gdn_cols'):extra['Q4_GDN_COLS']=str(a['gdn_cols'])
        extra['Q4_PEER']=str(a['peer'])
        if a.get('expert_clock'):
            extra.update(Q4_WAITS=str(d/'waits.tsv'),Q4_CONTROL=str(d/'share.txt'))
        if a.get('layout_mode'):
            assert a['layout_mode'] in (1,2,3)
            extra['Q4_LAYOUT_MODE']=str(a['layout_mode'])
        if a.get('split_prompt'):
            if not 0<a['split_prompt']<=a['peer']:raise ValueError('invalid prompt mirror size')
            extra['Q4_PREFILL_PEER']=str(a['split_prompt'])
    for name in ('q8chunk','q8direct','q8scale','q8split'):
        if name in a:
            variant=name
            if name=='q8split':
                if a.get('packed_return'):variant='q8packed'
                if a.get('remote_return'):variant='q8remote'
                if a.get('short_split'):variant='q8short'
                if a.get('scale_tile'):variant='q8tile'
                if a.get('middle'):variant='q8middle'
                if a.get('parallel_reduce'):variant='q8reduce'
                if a.get('attn_parts'):
                    variant='q8dep' if a.get('attn_dependency') else 'q8balance'
                    extra['Q4_ATTN_PARTS']=str(a['attn_parts'])
                    if a['attn_direct']:extra['Q4_ATTN_DIRECT']='1'
            lib=P/'build'/(variant+'.so')
            if hashlib.sha256(lib.read_bytes()).hexdigest()!=a[name]:raise RuntimeError('Q8 binary changed')
            extra['LD_PRELOAD']=str(lib)+':'+extra['LD_PRELOAD']
    if a.get('quota'):
        source=(P/'build/balanced.json' if a.get('balanced') else P/'trials'/a['placement_source']/'ranking.json').read_bytes()
        if hashlib.sha256(source).hexdigest()!=a['order_sha']:raise ValueError('calibration changed')
        order=json.loads(source)
        if len(order)!=40 or any(sorted(layer)!=list(range(256)) for layer in order):raise ValueError('bad ranking')
        (d/'order.bin').write_bytes(b''.join(bytes(layer) for layer in order))
        extra.update(Q4_ORDER=str(d/'order.bin'),Q4_SHARE=str(a['quota']))
    if a.get('routes'):
        extra.update(LD_PRELOAD=str(P/'build/routes.so')+':'+extra['LD_PRELOAD'],Q4_ROUTES=str(d/'routes.txt'))
    if a.get('maskdecode'):
        graph=P/'build/maskdecode/libllama.so.1'
        if hashlib.sha256(graph.read_bytes()).hexdigest()!=a['graph_sha']:raise RuntimeError('decode graph changed')
        extra.update(LD_PRELOAD=str(graph)+':'+extra['LD_PRELOAD'],Q4_MASK_DEVICE=str(a['maskdecode']))
    if a.get('head_rows'):
        head=P/'build'/('headtile.so' if a.get('scale_tile') else 'headmiddle.so' if a.get('middle') else 'headshort.so' if a.get('short_head') else 'headsplit.so')
        if hashlib.sha256(head.read_bytes()).hexdigest()!=a['head_sha']:raise RuntimeError('target projection library changed')
        extra.update(LD_PRELOAD=str(head)+':'+extra['LD_PRELOAD'],Q4_HEAD_ROWS=str(a['head_rows']))
    if a.get('attn_trace'):
        tracer=P/'build/attn_trace.so'
        assert hashlib.sha256(tracer.read_bytes()).hexdigest()==a['attn_trace']
        extra.update(LD_PRELOAD=str(tracer)+':'+extra['LD_PRELOAD'],Q4_ATTN_TRACE=str(d/'armed'))
    if a.get('allpools'):
        graph=P/'build/allpools/libllama.so.1'
        if hashlib.sha256(graph.read_bytes()).hexdigest()!=a['allpools']:
            raise RuntimeError('private model graph changed')
        extra['LD_PRELOAD']=str(graph)+':'+extra['LD_PRELOAD']
    if a.get('submission'):
        extra.update(submission_env(a['submission']))
    if a.get('draft_vocab'):
        lib=P/'build/vocab.so'
        if hashlib.sha256(lib.read_bytes()).hexdigest()!=a['vocab_sha']:
            raise RuntimeError('private vocabulary binary changed')
        extra.update(LD_PRELOAD=str(lib)+':'+extra['LD_PRELOAD'],Q4_VOCAB=str(a['draft_vocab']))
    if a.get('graph_inputs'):
        graph=P/'build/graph_inputs.so'
        if hashlib.sha256(graph.read_bytes()).hexdigest()!=a['graph_inputs']:raise RuntimeError('graph inspector changed')
        extra.update(LD_PRELOAD=str(graph)+':'+extra['LD_PRELOAD'],Q4_GRAPH_INPUTS=str(d/'inputs.txt'))
    if a.get('deterministic'):
        lib=P/'build/deterministic.so'
        if hashlib.sha256(lib.read_bytes()).hexdigest()!=a['deterministic']:
            raise RuntimeError('deterministic shim changed')
        extra.update(LD_PRELOAD=str(lib)+':'+extra['LD_PRELOAD'])
    if a.get('submit_probe'):
        import submit_probe
        assert a==submit_probe.config()
        extra.update(LD_PRELOAD=str(P/'build/submit.so')+':'+extra['LD_PRELOAD'],
                     Q4_CPU_LOG=str(d/'cpu.tsv'),Q4_DELAY=str(d/'delay'))
    if a.get('stop_probe'):
        lib=P/'build/stop_trace.so'
        if hashlib.sha256(lib.read_bytes()+(P/'stop_trace.py').read_bytes()).hexdigest()!=a['stop_probe']:
            raise RuntimeError('stop trace changed')
        extra.update(LD_PRELOAD=str(lib)+':'+extra['LD_PRELOAD'],Q4_STOP_TRACE=str(d/'stop.tsv'))
    if a.get('prefill_trace'):
        extra.update(Q4_PREFILL_LOG=str(d/'nodes.tsv'),Q4_ARM=str(d/'trace_on'))
    if a.get('input_probe'):
        lib=P/'build/input_probe.so'
        if hashlib.sha256(lib.read_bytes()+(P/'input_probe.py').read_bytes()).hexdigest()!=a['input_probe']:
            raise RuntimeError('input probe changed')
        extra.update(LD_PRELOAD=str(lib)+':'+extra['LD_PRELOAD'],Q4_INPUT_TRACE=str(d/'inputs.tsv'))
    if a.get('dispatch_arm'):
        extra.update(LD_PRELOAD=str(P/'build/dispatch_trace.so')+':'+extra['LD_PRELOAD'],
                     Q4_DISPATCH=str(d/'dispatch.tsv'),ZE_ENABLE_TRACING_LAYER='1')
    if a.get('process_clock'):
        extra.update(LD_PRELOAD=str(P/'build/process_clock.so')+':'+extra['LD_PRELOAD'],
                     Q4_PROCESS_CLOCK=str(d/'process.tsv'))
    if a.get('stage_sample') or a.get('prompt_sample'):
        extra.update(Q4_STAGE_LOG=str(d/'stage.tsv'),Q4_STAGE_ARM=str(d/'stage.arm'))
    if a.get('timeline'):extra['Q4_TIMELINE']=str(d/'timeline.tsv')
    if a.get('hot_trace'):
        extra.update(LD_PRELOAD=str(P/'build/profile.so')+':'+extra['LD_PRELOAD'],
                     Q4_TRACE=str(d/'kernels.tsv'),ZE_ENABLE_TRACING_LAYER='1',
                     LD_LIBRARY_PATH=str(P/'build')+':'+os.environ['LD_LIBRARY_PATH'])
    if a.get('width_probe'):
        cfg=(P.parent/'speed/lookup.ini').read_text()
        replay=P/'build/width_probe.so'
        if hashlib.sha256(replay.read_bytes()).hexdigest()!=a['width_probe']:raise RuntimeError('replay binary changed')
        extra.update(LD_PRELOAD=str(replay)+':'+str(P/'build/process_clock.so')+':'+extra['LD_PRELOAD'],
            Q4_PROCESS_CLOCK=str(d/'process.tsv'),Q4_DIAGNOSTIC=str(d/'proposal'))
    if a.get('diagnostic'):
        cfg=(P.parent/'speed/lookup.ini').read_text()
        extra=dict(LD_PRELOAD=str(P/'diagnostic.so'),Q4_DIAGNOSTIC=str(d/'proposal'))
    if a.get('q8out'):
        outlib=P/'build'/('q8localout.so' if a.get('output_local') else 'q8out.so')
        if hashlib.sha256(outlib.read_bytes()).hexdigest()!=a['q8out']:
            raise RuntimeError('output projection library changed')
        extra['LD_PRELOAD']=str(outlib)+':'+extra['LD_PRELOAD']
    if a.get('device_sample'):
        extra.update(LLAMA_ARG_BACKEND_SAMPLING='1')
    if a.get('worker_canary'):
        import worker_canary
        assert worker_canary.digest()==a['worker_canary']
        extra,cfg=worker_canary.stage(d,extra,cfg,a)
    (d/'model.ini').write_text(cfg)
    if a.get('readback_probe'):
        import readback
        assert readback.digest()==a['readback_probe']
        extra.update(LD_PRELOAD=str(P/'build/readback.so')+':'+extra['LD_PRELOAD'],Q4_READBACK=str(d/'readback.tsv'))
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    result=dict(config=a,passed=False)
    if a.get('submission'):result['requested_env']=submission_env(a['submission'])
    with open(d/'server.log','w') as log:
        proc=subprocess.Popen([server,'--host','127.0.0.1','--port',str(port),'--models-preset',d/'model.ini','--models-max','1','--models-autoload'],stdout=log,stderr=log,start_new_session=True,env=dict(os.environ,**extra,GGML_SYCL_XMX_MAX_COLS=str(a.get('xmx',80)),GGML_SYCL_MMID_SCHED=str(a.get('sched',1)),GGML_SYCL_ENABLE_GRAPH=str(a.get('graph',0)),GGML_SYCL_MMVQ_WIDE=str(a['wide']),GGML_SYCL_FUSE_CONV_WINDOW=str(a['conv'])))
        try:
            time.sleep(2)
            assert proc.poll() is None
            if a.get('prompt_pack'):
                # First-use bit comparisons run before any measured work.
                infer(port,'List the first ten primes.',32,timeout=175)
                infer(port,'Count the following words. '+' word'*320,8,timeout=90)
            if a.get('worker_canary'):
                import worker_canary
                result['worker_canary']=worker_canary.capture(port,d,proc)
                return result
            if a.get('prefill_trace'):
                from prefill_trace import capture
                result['prefill_trace']=capture(port,d)
                if a.get('deterministic') and 'q4_deterministic_dnnl active' not in (d/'server.log').read_text():
                    raise RuntimeError('oneDNN deterministic hook not observed')
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('readback_probe'):
                from device_sample import capture as device_capture
                result['readback']=(device_capture if a.get('device_sample') else readback.capture)(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('submit_probe'):
                import submit_probe
                result['submit_probe']=submit_probe.capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('row_probe'):
                import row_probe
                assert a==row_probe.config(a.get('route_snapshot',False))
                result['row_probe']=row_probe.capture(port,d)
                if a.get('route_snapshot'):
                    import re
                    hits=re.findall(r'q4_route_snapshot width=(\d+) layer=(\d+)',(d/'server.log').read_text())
                    result['snapshot_layers']={w:sorted(int(l) for width,l in hits if width==w) for w in sorted(set(x[0] for x in hits))}
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('carry_probe'):
                import carry_probe
                assert a==carry_probe.config()
                result['carry_probe']=carry_probe.capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('stop_probe'):
                if a.get('input_probe'):from input_probe import capture
                else:from stop_trace import capture
                result['stop_report']=capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('opportunity'):
                import opportunity
                assert a==opportunity.config()
                result['opportunity']=opportunity.capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('calibrate'):
                import draft_calibration
                assert a['calibrate']==draft_calibration.digest()
                result['calibration']=draft_calibration.capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('rank_trace'):
                from rank_trace import capture
                result['draft_ranks']=capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('width_probe'):
                from width_probe import capture
                result['widths']=capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('attn_trace'):
                from attn_trace import capture
                result['attention']=capture(port,d,a['trace_ref'])
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('routes'):
                from route_stats import analyze,balanced
                from q4bench import prompts
                from agentbench import run_one
                if a.get('placement'):
                    import placement
                    for task in placement.calibration:infer(port,task,36)
                    order,result['calibration']=placement.fit(d/'routes.txt')
                    (d/'ranking.json').write_text(json.dumps(order))
                    result['balance']=placement.report(P/'trials/64624a2e5590/routes.txt',order)
                    return result
                result['balanced']=balanced(P/'build/dual.out')
                result['correct']=run_one(port,'chores')['ok']
                for name,task in prompts(False).items():
                    infer(port,task,32)
                if a.get('ffn'):
                    result['graph']=[l for l in (d/'server.log').read_text().splitlines() if 'q4_context' in l or 'q4_op ' in l]
                result['routes']=analyze(d/'routes.txt')
                return result
            if a.get('dispatch_arm'):
                from dispatch import capture
                result['counts']=capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('expert_clock'):
                import expert_report
                assert a['expert_clock']==expert_report.digest()
                result['expert_report']=expert_report.capture(port,d)
                check_remote(a,result,(d/'server.log').read_text())
                return result
            if a.get('process_clock'):
                from clock_report import capture
                if a.get('prompt_sample'):
                    import prompt_sample
                    assert prompt_sample.digest()==a['prompt_sample']
                    result['prompt_sample']=prompt_sample.capture(port,d)
                elif a.get('stage_sample'):
                    import stage_sample
                    assert stage_sample.digest()==a['stage_sample']
                    result['stage_sample']=stage_sample.capture(port,d)
                elif a.get('round_budget'):
                    import round_budget
                    if round_budget.digest()!=a['round_budget']:raise RuntimeError('clock probe changed')
                    result['budget']=round_budget.capture(port,d)
                else:
                    result['clock']=capture(port,d)
                trace=(d/'server.log').read_text()
                check_remote(a,result,trace)
                if a.get('deterministic') and 'q4_deterministic_dnnl active' not in trace:
                    raise RuntimeError('oneDNN deterministic hook not observed')
                if trace.count('q4_ffn layer=')!=40 or 'compact logits active' not in trace:
                    raise RuntimeError('inactive FFN or sampler')
                return result
            if a.get('hot_trace'):
                from trace_summary import summarize
                from agentbench import run_one
                from q4bench import prompts
                infer(port,'List the first ten primes.',12,timeout=175)
                result['correct']=run_one(port,'chores')['ok']
                if a.get('timeline'):(d/'timeline.tsv').touch()
                infer(port,prompts(False)['prose'],64 if a.get('timeline') else 32)
                if a.get('timeline'):
                    from trace_summary import overlap
                    result['overlap_us']=overlap(d/'timeline.tsv')
                    if a.get('profiler'):
                        from trace_summary import exclusive
                        result['exclusive_us']=exclusive(d/'timeline.tsv')
                    check_remote(a,result,(d/'server.log').read_text())
                    if not any(g.endswith('-n4') and v.get('both',0)>0 for g,v in result['overlap_us'].items()):
                        raise RuntimeError('No four-row hardware overlap measured')
                result['trace']=summarize(d/'kernels.tsv')
                if a.get('q8direct'):
                    trace=(d/'server.log').read_text()
                    result['direct_xmx']=[l for l in trace.splitlines() if 'q4_direct_xmx' in l]
                    result['ffn_layers']=trace.count('q4_ffn layer=')
                    if not result['direct_xmx'] or result['ffn_layers']!=40:
                        raise RuntimeError('profile path inactive')
                logtext=(d/'server.log').read_text()
                if not all(flag in logtext for flag in ('q4_wide_prefill','q4_burst','compact logits active')):
                    raise RuntimeError('missing trace instrumentation')
                result['compact_active']=True
                return result
            if a.get('full_context'):
                from context_probe import probe as capacity_probe
                result['capacity']=capacity_probe(port)
                trace=(d/'server.log').read_text()
                import re
                result['ffn_layers']=len(set(re.findall(r'q4_ffn layer=(\d+) peer='+str(a.get('peer'))+r'\b',trace)))
                result['direct_xmx']=[l for l in trace.splitlines() if 'q4_direct_xmx' in l]
                result['compact_active']='compact logits active' in trace
                check_remote(a,result,trace)
                if a.get('deterministic') and 'q4_deterministic_dnnl active' not in trace:
                    raise RuntimeError('oneDNN deterministic hook not observed')
                result['capacity']['runtime_verified']=bool(
                    (not a.get('compact') or result['compact_active'])
                    and (not a.get('ffn') or result['ffn_layers']==40)
                    and (not a.get('q8direct') or result['direct_xmx']))
                return result
            if a.get('stability'):
                from stability import run as checks,report
                reps=a.get('audit_reps',5)
                checks(port,d/'quality.jsonl',reps)
                # Tool calls alone may never ask for a short block. Exercise the
                # three-row verifier separately, outside all scored requests.
                if a.get('learned_stop') and 'q4_draft 2 ' not in (d/'server.log').read_text():
                    from draft_calibration import validation
                    infer(port,validation[0],256)
                    result['audit_probe']=True
                result['quality']={'production':report(P/'stability-base.jsonl'),'candidate':report(d/'quality.jsonl',reps)}
                trace=(d/'server.log').read_text()
                if a.get('ffn'):
                    import re
                    result['ffn_layers']=len(set(re.findall(r'q4_ffn layer=(\d+) peer='+str(a['peer'])+r'\b',trace)))
                    if result['ffn_layers']!=40:raise RuntimeError('Missing FFN coverage')
                check_remote(a,result,trace)
                for variant,tag in [('q8direct','direct'),('q8scale','scale'),('q8chunk','short')]:
                    if a.get(variant):
                        hits=[l for l in trace.splitlines() if f'q4_{tag}_xmx' in l]
                        if not hits:raise RuntimeError('Missing Q8 dispatch in stability test')
                        result[tag+'_xmx']=hits
                if a.get('deterministic') and 'q4_deterministic_dnnl active' not in trace:
                    raise RuntimeError('oneDNN deterministic hook not observed')
                if not all(flag in trace for flag in ('q4_wide_prefill','q4_burst','compact logits active')):
                    raise RuntimeError('missing trial instrumentation')
                result['compact_active']=True
                return result
            if a.get('cache_trial'):
                from cachebench import paired,summarize
                infer(port,'List the first ten primes.',32)
                paired(port,d/'paired.jsonl')
                result['production']=summarize(P/'agent-paired.jsonl')
                result['candidate']=summarize(d/'paired.jsonl')
                result['initial_reuse_correct']=sum(json.loads(row)['ok'] for row in (P/'agent-reuse.jsonl').read_text().splitlines())
                logtext=(d/'server.log').read_text()
                if 'compact logits active' not in logtext or 'q4_draft' not in logtext:
                    raise RuntimeError('adaptive sampler inactive')
                return result
            if a.get('agent_only'):
                from agentbench import run as agent_run,evaluate
                infer(port,'List the first ten primes.',32)
                agent_run(port,d/'agent.jsonl')
                result['agent']=evaluate(P/'agent-base.jsonl',d/'agent.jsonl')
                logtext=(d/'server.log').read_text()
                if 'compact logits active' not in logtext or 'q4_draft' not in logtext:
                    raise RuntimeError('adaptive sampler inactive')
                return result
            if a.get('coalesce'):
                if str(prefill) not in Path(f'/proc/{proc.pid}/maps').read_text():
                    raise RuntimeError('Private server not mapped')
                result['prefill_sha256']=hashlib.sha256(prefill.read_bytes()).hexdigest()
            if a.get('unbroken') or a.get('coalesce'):
                from agentbench import run as agent_run,evaluate
                infer(port,'List the first ten primes.',32,timeout=175 if a.get('ffn') else 90)
                agent_run(port,d/'agent.jsonl')
                result['agent']=evaluate(P/'agent-base.jsonl',d/'agent.jsonl')
            if a.get('profile'):
                from trace_summary import summarize
                from q4bench import prompts
                response=infer(port,prompts(False)['prose'],48)
                if a.get('prefill'):
                    from agentbench import run_one
                    result['workflow']=run_one(port,'schedule')
                result['profile']=summarize(d/'kernels.tsv')
                result['tokens']=len(response['ids'])
                return result
            if a.get('diagnostic'):
                from verifier_probe import probe
                result['probe']=probe(port,d)
                return result
            if a.get('fuse'):
                from phases import summarize
                run(port,d/'reference.jsonl',reps=1)
                (d/'on').touch()
            run(port,d/'screen.jsonl',reps=1)
            if a.get('fuse'):
                result['phases']=summarize(d)
                if not any(k.startswith('1-') for k in result['phases']):raise RuntimeError('fusion inactive')
                result['paired']=score(d/'reference.jsonl',d/'screen.jsonl',1)
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/slots?model={model}',timeout=5) as f:
                slots=json.load(f)
            if len(slots)!=1 or slots[0]['n_ctx']!=131072:raise RuntimeError('slot capacity changed')
            result['context']=slots[0]['n_ctx']
            if a.get('wide_prefill'):
                result['merged_prompts']=(d/'server.log').read_text().count('q4_wide_prefill')
                if not result['merged_prompts']:raise RuntimeError('Wide prefill inactive')
            if a.get('ffn'):
                import re
                result['ffn_layers']=len(set(re.findall(r'q4_ffn layer=(\d+) peer='+str(a['peer'])+r'\b',(d/'server.log').read_text())))
                if result['ffn_layers']!=40:raise RuntimeError('Incomplete FFN coverage '+str(result['ffn_layers']))
            check_remote(a,result,(d/'server.log').read_text())
            if a.get('q8scale'):
                result['scale_xmx']=[l for l in (d/'server.log').read_text().splitlines() if 'q4_scale_xmx' in l]
                if not all(any(f'N={n} ' in l for l in result['scale_xmx']) for n in (4,12)):
                    raise RuntimeError('Scale Q8 dispatch incomplete')
            if a.get('q8direct'):
                result['direct_xmx']=[l for l in (d/'server.log').read_text().splitlines() if 'q4_direct_xmx' in l]
                if not all(any(f'N={n} ' in l for l in result['direct_xmx']) for n in (4,a['depth']+1)):
                    raise RuntimeError('Direct Q8 dispatch incomplete')
            if a.get('q8chunk'):
                result['short_xmx']=[l for l in (d/'server.log').read_text().splitlines() if 'q4_short_xmx' in l]
                if not result['short_xmx']:raise RuntimeError('Short Q8 dispatch inactive')
            if a.get('deterministic') and 'q4_deterministic_dnnl active' not in (d/'server.log').read_text():
                raise RuntimeError('oneDNN deterministic hook not observed')
            result['score']=score(P/'base.jsonl',d/'screen.jsonl',1)
            if a.get('survival'):
                import re,collections
                lengths=re.findall(r'q4_draft (\d+) ',(d/'server.log').read_text())
                if a.get('burst'):
                    result['burst_screen_count']=(d/'server.log').read_text().count('q4_burst ')
                    if not result['burst_screen_count']:raise RuntimeError('burst inactive')
                if not lengths:raise RuntimeError('adaptive draft inactive')
                result['screen_lengths']=dict(collections.Counter(lengths))
                if a.get('extension'):
                    result['extended']=(d/'server.log').read_text().count('q4_extension predicted=')
                    if not result['extended']:raise RuntimeError('no additional extended blocks')
                if a.get('suffix'):
                    hits=re.findall(r'q4_suffix mode=(\d+) match=(\d+) saved=(\d+)',(d/'server.log').read_text())
                    minimum,saved={1:(8,8),2:(12,10),3:(16,10)}[a['suffix']]
                    if not hits or any(int(m)!=a['suffix'] or int(n)<minimum or int(k)!=saved for m,n,k in hits):
                        raise RuntimeError('missing or invalid MTP suffix reuse')
                    result['suffix_screen']=dict(hits=len(hits),skipped=saved*len(hits))
                if a.get('ladder'):
                    result['ladder_checks']=(d/'server.log').read_text().count('q4_ladder ')
                    allowed={'3','7','11'}
                    if a.get('middle'):allowed.update(('4','5','6'))
                    if a.get('short_split') and a.get('early'):
                        required={'2'} if a.get('learned_stop') else {'1','2'}
                        allowed.update(required)
                        if not required<=set(lengths):
                            raise RuntimeError('short ladder paths missing')
                    if not result['ladder_checks'] or not set(lengths)<=allowed:
                        raise RuntimeError('unexpected ladder dispatch')
            if a.get('narrow') or a.get('reuse_planes'):
                children=Path(f'/proc/{proc.pid}/task/{proc.pid}/children').read_text().split()
                children.extend(c for f in Path(f'/proc/{proc.pid}/task').glob('*/children') for c in f.read_text().split())
                if not any(str(kernel) in Path(f'/proc/{c}/maps').read_text() for c in set(children)):
                    raise RuntimeError('Private SYCL backend not mapped')
                result['kernel_sha256']=hashlib.sha256(kernel.read_bytes()).hexdigest()
            if a.get('compact'):
                result['compact_active']='compact logits active' in (d/'server.log').read_text()
                if not result['compact_active']:
                    result['error']='compact path unused'
                    result.pop('score')
                    return result
            control=P/'trials/a57c96b6b3e7'
            if not a.get('control') and (control/'repeat.jsonl').exists():
                result['cold_control']=score(control/'screen.jsonl',d/'screen.jsonl',1)
            cold=result.get('cold_control',result['score'])
            if a.get('q8split') and result['score']['geomean']<0.85:
                result['rejected']='slow attention screen'
                return result
            if a.get('drift_source'):
                from drift import compare
                run(port,d/'repeat.jsonl')
                result['repeat']=score(P/'base.jsonl',d/'repeat.jsonl')
                result['drift']=compare(P/'base.jsonl',d)
                return result
            if a.get('control') or (result['score']['parity'] and (a.get('dflash2') or a.get('head_q4') or a.get('narrow') or (a.get('compact') and cold['floor']>=0.97) or cold['floor']>=1.02 or result['score']['floor']>=1.1)):
                run(port,d/'repeat.jsonl')
                result['repeat']=score(P/'base.jsonl',d/'repeat.jsonl')
                if 'cold_control' in result:
                    result['warm_control']=score(control/'repeat.jsonl',d/'repeat.jsonl')
                if not a.get('control') and result['repeat']['parity'] and result['repeat']['floor']>=1.08:
                    from agentbench import run as agent_run,evaluate
                    if 'agent' not in result:agent_run(port,d/'agent.jsonl')
                    result['agent']=evaluate(P/'agent-base.jsonl',d/'agent.jsonl')
                    if result['repeat']['floor']>=4 and result['agent']['ok'] and result['agent']['floor']>=4:
                        run(port,d/'hold.jsonl',True)
                        result['hold']=score(P/'hold.jsonl',d/'hold.jsonl')
                        if result['hold']['floor']>=4 and result['hold']['parity']:
                            from stability import run as checks,report
                            checks(port,d/'quality.jsonl',FINAL_REPS)
                            result['repeatability']=report(d/'quality.jsonl',FINAL_REPS)
                            result['passed']=reliable(result['repeatability'])
        finally:
            with contextlib.suppress(ProcessLookupError):os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    return result
def worker_credit():
    # Only grant credit for the known live worker. Recheck actual free
    # memory under both device locks before allocating anything.
    pid=subprocess.check_output(['systemctl','--user','show',router,'-p','MainPID','--value'],text=True).strip()
    path=P.parents[1]/'qwen4-35b-a3b/releases/37df153d7231/libggml-sycl.so.1'
    children={x for f in Path(f'/proc/{pid}/task').glob('*/children') for x in f.read_text().split()}
    if len(children)==1 and str(path) in Path(f'/proc/{children.pop()}/maps').read_text():
        return 80*40*3*4096*210+480*1024**2,93120*2176+160*1024**2
    return 0,0

def headroom(a,credit=(0,0)):
    rows=subprocess.check_output([P/'build/memory_probe'],text=True,timeout=15,
        env=dict(os.environ,ZE_ENABLE_SYSMAN='1')).splitlines()
    if len(rows)!=2:return False
    free=[int(row.split()[1])+c for row,c in zip(rows,credit)]
    peer=a['peer']*40*3*4096*210+2*1024**3
    if a.get('q8out') and not a.get('output_local'):peer+=170*1024**2
    if a.get('q8split'):peer+=max(512,120*a.get('attn_parts',4))*1024**2
    return free[0]>=peer and (not a.get('head_rows') or free[1]>=a['head_rows']*2176+160*1024**2)

def validate_options(args):
    options=set("""
--agents --attention-packed --attention-remote --attention-split --burst --cache-test
--carry-probe --coalesce --dflash2 --dispatch --early --ffn --full-context --fuse
--fused-route-probe --hot-trace --narrow --opportunity --pf --placement --prefill --probe
--process-clock --profile --prompt-sample --q8-trace --q8chunk --q8direct --q8scale --quad
--ranked --remote-audit --remote-ffn --reuse-planes --route-snapshot --routes --row-probe
--skinny --skinny-gate --stability --stream-probe --submit-probe --tensor --timeline --token
--unbroken --wide-prefill
    """.split())
    unknown=[arg for arg in args if arg.startswith('--') and arg not in options]
    if unknown:raise ValueError(f'Unknown research options {unknown}')


def main():
    raise SystemExit("Archived systemd controller. Use tools/benchmark.py on an isolated worker.")
    validate_options(sys.argv[1:])
    for old in sorted(P.glob('trials/*')):
        if not (old/'restored').exists():
            raise RuntimeError(f'Incomplete trial {old}')
        if not (old/'shared').exists():
            subprocess.run([sys.executable,P/'share.py',old.name],check=True,timeout=120)
            return
    a=dict(diagnostic=True,revision=2,depth=3,threads=6,match=0,wide=1,conv=1) if '--probe' in sys.argv else choose()
    if '--tensor' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),tensor=True,split=32)
    if '--dflash2' in sys.argv:
        depth=int(os.environ.get('DFLASH_DEPTH','3'))
        if not 1<=depth<=7:raise ValueError('invalid DFlash2 depth')
        a=dict(dflash2=True,depth=depth,threads=6,match=0,span=0,compact=1,wide=1,conv=1,split=40)
        assert (P/'build/dflash/q8.gguf').stat().st_size==431124544
    if '--fuse' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),fuse=1)
        assert (P/'build/fuse/libllama-common.so.1').exists()
    if '--cache-test' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),cache_trial=True)
    if '--coalesce' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),coalesce=True)
    if '--unbroken' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),unbroken=True)
    if '--agents' in sys.argv:
        a=dict(json.loads((P/'trials/e24917174bbd/config.json').read_text()),agent_only=True)
    if '--early' in sys.argv:
        parent=json.loads((P/'trials/e24917174bbd/config.json').read_text())
        a=dict(parent,early=0.25)
    if a and a.get('early') and not (P/'build/early/libllama-common.so.1').exists():
        raise RuntimeError('Build early sampler first')
    if '--remote-audit' in sys.argv:a=dict(direct_config(True,False),stability=True)
    if '--remote-ffn' in sys.argv:a=direct_config(False,True)
    if '--attention-remote' in sys.argv:
        a=dict(ranked_config(50),q8split=hashlib.sha256((P/'build/q8remote.so').read_bytes()).hexdigest(),remote_return=True)
    if '--attention-packed' in sys.argv:
        a=dict(ranked_config(50),q8split=hashlib.sha256((P/'build/q8packed.so').read_bytes()).hexdigest(),packed_return=True)
    if '--attention-split' in sys.argv:
        a=dict(ranked_config(50),q8split=hashlib.sha256((P/'build/q8split.so').read_bytes()).hexdigest())
    if '--full-context' in sys.argv:
        a=dict(ranked_config(50),full_context=True)
    if '--ranked' in sys.argv:a=ranked_config(int(sys.argv[sys.argv.index('--ranked')+1]))
    if '--q8scale' in sys.argv:a=q8_config('q8scale')
    if '--q8direct' in sys.argv:
        a=dict(ffn_config('0'),q8direct=hashlib.sha256((P/'build/q8direct.so').read_bytes()).hexdigest())
    if '--q8chunk' in sys.argv:
        a=dict(ffn_config('0'),q8chunk=hashlib.sha256((P/'build/q8chunk.so').read_bytes()).hexdigest())
    if '--ffn' in sys.argv:
        mode=sys.argv[sys.argv.index('--ffn')+1]
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),ffn=mode)
        if mode=='probe':a['routes']=True
        else:a=ffn_config(mode)
        if not backend_path(a).is_file():raise FileNotFoundError(backend_path(a))
    if '--routes' in sys.argv:
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),routes=True)
        assert (P/'build/routes.so').exists()
    if '--stream-probe' in sys.argv:
        a=dict(stream_probe=hashlib.sha256((P/'build/read_probe').read_bytes()).hexdigest(),reference='146a51f03963')
    if '--dispatch' in sys.argv:
        parent_id='09f5977f2ab8' if '--fused-route-probe' in sys.argv else '146a51f03963'
        a=json.loads((P/'trials'/parent_id/'config.json').read_text())
        assert key(a)==parent_id
        a['dispatch_probe']=hashlib.sha256((P/'build/dispatch_trace.so').read_bytes()).hexdigest()
    if '--submit-probe' in sys.argv:
        import submit_probe
        a=submit_probe.config()
    if '--row-probe' in sys.argv:
        import row_probe
        a=row_probe.config('--route-snapshot' in sys.argv)
    if '--carry-probe' in sys.argv:
        import carry_probe
        a=carry_probe.config()
    if '--opportunity' in sys.argv:
        import opportunity
        a=opportunity.config()
    if '--prompt-sample' in sys.argv:
        import prompt_sample
        a=dict(json.loads((P/'trials/cc2733dcd4a0/config.json').read_text()),process_clock=True,prompt_sample=prompt_sample.digest())
        a['ffn_sha']=hashlib.sha256(backend_path(a).read_bytes()).hexdigest()
    if '--process-clock' in sys.argv:
        parent=direct_config(True,False)
        if '--token' in sys.argv:
            parent.update(paired=True,ffn='ranked-token',token_pack=True)
            parent['ffn_sha']=hashlib.sha256(backend_path(parent).read_bytes()).hexdigest()
        a=dict(parent,process_clock=True)
    if '--timeline' in sys.argv:
        a=dict(direct_config(True,False),hot_trace=True,timeline=2)
    if '--q8-trace' in sys.argv:
        a=dict(q8_config('q8direct'),hot_trace=True)
    if '--placement' in sys.argv:
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),routes=True,placement=True)
    if '--hot-trace' in sys.argv:
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),hot_trace=True)
    if '--stability' in sys.argv:
        from stability import report
        report(P/'stability-base.jsonl')
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),stability=True)
    if '--wide-prefill' in sys.argv:
        parent=P/'trials/1339d2ea8890'
        if not json.loads((parent/'result.json').read_text())['repeat']['parity']:raise RuntimeError('parent rejected')
        a=dict(json.loads((parent/'config.json').read_text()),wide_prefill=True)
    if a and a.get('wide_prefill') and not (P/'build/wide/libllama-server-impl.so').exists():
        raise FileNotFoundError('missing wide prefill backend')
    if '--burst' in sys.argv:
        a=dict(json.loads((P/'trials/58d3dae5ca7f/config.json').read_text()),burst=float(os.getenv('Q4_BURST','0.99999')))
    if a and a.get('burst') and not (P/'build/burst/libllama-common.so.1').exists():
        raise FileNotFoundError('Missing private burst sampler')
    if '--pf' in sys.argv:
        lead=int(os.environ.get('Q4_PF','4'))
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),pf=lead)
    if a and a.get('tiles'):
        lead=int(a['variant'][2:])
        assert a==pf_screen(lead) and lead in (1,2,4)
        if not idle():return
        if not (P/'build'/a['variant']/'libggml-sycl.so.1').is_file():
            subprocess.run([sys.executable,P/'build_prefetch.py',str(lead)],check=True,timeout=100)
        if not idle():return
        subprocess.run([sys.executable,P/'tiles.py','--rotate','--pf',str(lead)],check=True)
        return
    if a and a.get('pf'):
        ref=P/'trials'/key(dict(tiles=True,reference='reuse',variant=f"pf{a['pf']}",rev=4))
        tile=json.loads((ref/'result.json').read_text())
        if not pf_worth_testing(tile) or not backend_path(a).is_file():
            raise RuntimeError('unverified prefetch kernel')
        if 'binaries' in tile:
            with backend_path(a).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=tile['binaries'][tile['config']['variant']]:
                    raise RuntimeError('kernel changed after prefetch screen')
    if '--skinny-gate' in sys.argv:
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),skinny=True,gate_only=True)
    if '--skinny' in sys.argv:
        a=dict(json.loads((P/'trials/da1a60ce1393/config.json').read_text()),skinny=True)
    if a and a.get('skinny') and not backend_path(a).is_file():
        raise FileNotFoundError('missing transposed Q6 kernel')
    if '--quad' in sys.argv:
        a=dict(json.loads((P/'trials/58d3dae5ca7f/config.json').read_text()),quad=True)
    if a and a.get('quad') and not (P/'build/quad/libggml-sycl.so.1').is_file():
        raise FileNotFoundError('missing unrolled Q6 backend')
    if '--reuse-planes' in sys.argv:
        a=dict(json.loads((P/'trials/72cb1ff06ae4/config.json').read_text()),reuse_planes=True)
    if a and a.get('reuse_planes') and not (P/'build/reuse/libggml-sycl.so.1').is_file():
        raise FileNotFoundError('missing Q6 plane reuse backend')
    if '--narrow' in sys.argv:
        a=dict(narrow=1,compact=1,depth=3,threads=6,match=0,span=0,wide=1,conv=1,split=40)
        if not (P/'build/narrow/libggml-sycl.so.1').exists():raise FileNotFoundError('missing private kernel')
    if '--prefill' in sys.argv:
        a=dict(profile=True,prefill=True,depth=3,match=0,threads=6,wide=1,conv=1)
    if '--profile' in sys.argv:
        a=dict(profile=True,revision=1,depth=3,match=0,threads=6,wide=1,conv=1)
    if a is None:
        print('Search frontier exhausted or target reached')
        return
    if a.get('coalesce') and not (P/'build/prefill/libllama-server-impl.so').is_file():raise FileNotFoundError('Missing private server')
    if a.get('survival') and not (P/'build/adaptive/libllama-common.so.1').is_file():
        raise FileNotFoundError('Missing adaptive library')
    if a.get('head_q4') and not (P/'build/draft-head-q4.gguf').is_file():
        raise FileNotFoundError('Missing draft head')
    if prod.read_bytes()!=(P/'baseline.ini').read_bytes(): raise RuntimeError("baseline changed")
    if not idle():return
    if a.get('peer') and not headroom(a,worker_credit()):
        print('Insufficient GPU headroom',flush=True)
        return
    if a.get('rows') and not backend_path(a).is_file():
        subprocess.run([sys.executable,P/'build_narrow.py','--quad' if a.get('quad') else '--reuse',
                        '--rows',str(a['rows'])],check=True,timeout=100)
        if not backend_path(a).is_file(): raise FileNotFoundError(backend_path(a))
    time.sleep(3)
    if not idle():return
    d=P/'trials'/key(a)
    d.mkdir(parents=True)
    (d/'config.json').write_text(json.dumps(a))
    try:
        (P/'maintenance').touch()
        unit('stop')
        with contextlib.ExitStack() as locks:
            for gpu in range(2):
                path=P.parents[1]/f'product/state/inference-device-locks/gpu-{gpu}.lock'
                handle=locks.enter_context(path.open('a'))
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.get('peer') and not headroom(a):
                raise RuntimeError('Insufficient free GPU memory after stopping router')
            if a.get('stream_probe'):
                from memory_work import run as read_test
                result=dict(config=a,passed=False,stream=read_test(d))
            elif a.get('dispatch_probe'):
                from dispatch import compare
                result=compare(a,d,execute)
            else:result=execute(a,d)
    except Exception as ex:
        result=dict(config=a,error=str(ex),passed=False)
    finally:
        unit('start')
        (P/'maintenance').unlink(missing_ok=True)
    (d/'result.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
    warm_router()
    (d/'restored').touch()
    subprocess.run([sys.executable,P/"share.py",d.name],check=True,timeout=120)
if __name__=='__main__':main()
