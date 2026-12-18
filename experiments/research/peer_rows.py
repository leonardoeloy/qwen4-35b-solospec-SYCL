"""Minimize peer output traffic at fixed unique-expert count."""
import re


def transform(header):
    def change(old,new):
        nonlocal header
        assert header.count(old)==1,old
        header=header.replace(old,new)
    change('const int limit=count,quota=percent;', '''const int limit=count,quota=percent;
    GGML_ASSERT(limit==80 && quota==50);
    static bool reported[40]={};
    if(!reported[layer] && nt==32){
        std::fprintf(stderr,"q4_peer_rows layer=%d nt=%d\\n",layer,nt);
        reported[layer]=true;
    }''')
    change('bits(8,cgh)','bits(11,cgh)')
    change('if(j<8)bits[j]=0;', 'if(j<11)bits[j]=0;')
    change('''sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>(bits[r>>5]).fetch_or(1u<<(r&31));''',
           '''using Atom=sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::work_group,
                    sycl::access::address_space::local_space>;
                unsigned mask=1u<<(r&31);
                unsigned old=Atom(bits[r>>5]).fetch_or(mask);
                if(r<limit && (old&mask))Atom(bits[8+(r>>5)]).fetch_or(mask);''')
    change('int total=0,before=0;', '''int total=0,before=0;
            bool repeated=r<limit && (bits[8+(r>>5)] & (1u<<(r&31)));''')
    change('''                int cnt=sycl::popcount(word);
                total+=cnt;''','''                total+=sycl::popcount(word);
                // Each expert stays on one GPU. Put singletons first
                // within the 80 eligible ranks, then break ties by rank.
                if(s>=3)continue;
                if(s==2)word&=65535u;
                unsigned multi=bits[8+s],single=word & ~multi;
                if(repeated)before+=sycl::popcount(single);
                word=repeated?multi:single;
                int cnt=sycl::popcount(word);''')
    return header


def checks(trace):
    layers=re.findall(r'q4_peer_rows layer=(\d+) nt=32\b',trace)
    if sorted(map(int,layers))!=list(range(40)):raise ValueError('missing peer row placement')
    return len(layers)


def assignments(ranks):
    from collections import Counter
    count=Counter(ranks)
    if not count or min(count)<0 or max(count)>=256:raise ValueError('invalid ranks')
    eligible=sorted(r for r in count if r<80)
    n=(len(count)+1)//2
    return eligible[:n],sorted(eligible,key=lambda r:count[r]>1)[:n]


def simulate(path,order):
    from collections import Counter,defaultdict
    from itertools import groupby
    lookup=[{e:r for r,e in enumerate(row)} for row in order]
    stats=defaultdict(Counter)
    for width,segment in groupby(path.read_text().splitlines(),key=lambda l:int(l.split()[0])):
        rows=list(segment)
        if width not in (4,8,12) or len(rows)%123:continue
        for i in range(0,len(rows),123):
            for layer in range(40):
                j=i+3*layer
                if rows[j]!=rows[j+1] or rows[j]!=rows[j+2]:raise ValueError('projection mismatch')
                ranks=[lookup[layer][int(e)] for e in rows[j].split()[1:]]
                if len(ranks)!=width*8:raise ValueError('bad route count')
                old,new=assignments(ranks)
                if len(old)!=len(new):raise ValueError('unique work changed')
                stats[width].update(layers=1,old=sum(r in old for r in ranks),new=sum(r in new for r in ranks))
    return dict(stats)
