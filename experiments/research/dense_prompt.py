"""One packed column per scheduled route. Private Q6-only ABI."""
def consumer(code):
    old='const int b0 = t * BN;'
    assert code.count(old)==1
    # Negative ne1 only used by the private prompt producer. Its route
    # slots are already 0..7, so no modulo is necessary.
    code=code.replace(old,'const int b0 = dst_rows.ne1==-8 ? tile.n0 : t * BN;')
    old='r1 = i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);'
    assert code.count(old)==1
    return code.replace(old,'r1 = dst_rows.ne1==-8 ? i1 : i1 % simd<int32_t, BN>((int32_t) dst_rows.ne1);')

def producer(code):
    for src,dst in [('auto map=map_mem.get();','auto active=offsets.get();auto map=map_mem.get();'),('pitch=nt*32','pitch=((routes+15)/16)*16+32'),
        ('auto tile=tiles[col/32];\n                int row=tile.n0+col%32;\n                if(row>=tile.n1)return;',
         'if(col>=active[256])return;\n                int row=col;'),
        ('(char*)dst,map,8,','(char*)dst,map,-8,'),
        ('q4_prompt_pack layer','q4_dense_prompt layer')]:
        assert code.count(src)==1,src
        code=code.replace(src,dst)
    return code
