"""Extend exact-sized short XMX kernels to all intermediate proposal widths."""
def extend(s):
    dispatch='else if(n==4)xmx_mul_mat_launch_ks'
    assert s.count(dispatch)==1 and s.count('(n>=2&&n<=4)||n==8')==1
    s=s.replace('(n>=2&&n<=4)||n==8','(n>=2&&n<=8)')
    extra=''.join(f'else if(n=={n})xmx_mul_mat_launch<T,{n},false>(weight,nullptr,input,dst,2048,half,n,pitch,ld,0,queue);\n            ' for n in (5,6,7))
    return s.replace(dispatch,extra+dispatch).replace('bit=n<4 ?', 'bit=(n<4||(n>=5&&n<=7)) ?')


def apply(patch):
    patch('        std::vector<double> survival(n_seq, 1.0);',
          '        std::vector<double> survival(n_seq, 1.0);\n        std::vector<bool> extended(n_seq,false);')
    patch('                    if (length==7) {',r'''                    static const double entry=std::atof(std::getenv("Q4_MIDDLE"));
                    if(length==3 && stop && survival[seq_id]>=entry){
                        extended[seq_id]=true;
                        stop=false;
                        std::fprintf(stderr,"q4_middle entry=%.3f p=%.9f\n",entry,survival[seq_id]);
                    }
                    if(extended[seq_id] && length>=4 && length<=6 && survival[seq_id]<entry)stop=true;
                    if (length==7) {''')


def coverage(trace,threshold,required=True):
    import re
    entries=[(float(x),float(p)) for x,p in re.findall(r'q4_middle entry=([.\d]+) p=([.\d]+)',trace)]
    if (required and not entries) or any(t!=threshold or p<t for t,p in entries):
        raise RuntimeError('missing or invalid confidence extension')
    pairs=re.findall(r'q4_(?:extra|q8split) verified blk\.(\d+)\.[^\n]*width=([567])\b',trace)
    heads=list(map(int,re.findall(r'q4_headsplit verified [^\n]*rows=248320 width=([567])\b',trace)))
    widths=sorted(set(int(n)+1 for n in re.findall(r'q4_verified ([456]) ',trace))|
                  set(heads)|{int(n) for _,n in pairs})
    for w in widths:
        if sorted(int(i) for i,n in pairs if int(n)==w)!=list(range(40)) or heads.count(w)!=1:
            raise RuntimeError(f'incomplete intermediate projection at width {w}')
    if required and not widths:raise RuntimeError('no intermediate verifier width')
    return dict(extensions=len(entries),widths=widths)
