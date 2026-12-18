from pathlib import Path
from unittest import TestCase
from build_esimd import specialize
from search import backend_path,ESIMD_MODES

class Q6(TestCase):
    def test_packed_bias(self):
        for position in range(4):
            for value in range(64):
                for other in (0,31,32,63):
                    codes=[other]*4
                    codes[position]=value
                    packed=int.from_bytes(bytes(codes),'little')
                    signed=((packed+0x60606060)^0x80808080).to_bytes(4,'little')
                    self.assertEqual([c-256 if c>=128 else c for c in signed],[c-32 for c in codes])

    def test_transposed_metadata(self):
        for rows,k in ((512,2048),(2048,512)):
            blocks=k//256
            pitch=blocks*16
            for m in range(0,rows,16):
                for b in range(blocks):
                    for w in range(4):
                        for r in range(16):
                            self.assertEqual((m+r)*pitch+4*(4*b+w),((m+r)*blocks+b)*16+4*w)
    def test_generation(self):
        src=Path(__file__).parent/'build/dense/pair.cpp'
        if not src.exists():self.skipTest('build the dense kernel first')
        for mode in ESIMD_MODES:
            code=specialize(src.read_text(),mode)
            self.assertEqual(code.count('static_for<0,8>::run(step)'),2 if mode in ('steps','blocksteps') else 0)
            self.assertEqual(code.count('0x60606060u'),int(mode=='signed'))
            self.assertEqual(code.count('scales=load_2d<uint32_t,4,16'),int(mode in ('blockscale','blocksteps')))
            self.assertEqual(backend_path(dict(esimd_mode=mode,dense_down=True)).parent.name,mode)
        with self.assertRaises(ValueError):backend_path(dict(esimd_mode='unknown'))

    def test_grf_geometry(self):
        src=Path(__file__).parent/'build/dense/pair.cpp'
        if not src.exists():self.skipTest('build the dense kernel first')
        for mode,rows,regs in [('rows8',8,128),('grf128',16,128),('rows8wide',8,256)]:
            code=specialize(src.read_text(),mode)
            self.assertEqual(code.count(f'grouped_gemm_arch<16,{rows},true>'),2)
            self.assertEqual(code.count(f'grf_size<{regs}>'),2)
            self.assertIn(f'size_t(nt)*{2048//rows},1',code)
            self.assertIn(f'size_t(nt)*{512//rows}*2,1',code)

    def test_prefetch_ranges(self):
        src=Path(__file__).parent/'build/dense/pair.cpp'
        if not src.exists():self.skipTest('build the dense kernel first')
        code=specialize(src.read_text(),'ahead')
        self.assertEqual(code.count('prefetch_2d<uint32_t,16,16>'),3)
        self.assertIn('if (ib+1 < s.bpr && !s.aos)',code)
        for k in (2048,512):
            blocks=k//256
            for ib in range(blocks-1):
                for pitch,offset in ((128,32*(ib+1)),(128,32*(ib+1)+16),(64,16*(ib+1))):
                    self.assertGreaterEqual(offset*4,pitch*(ib+1))
                    self.assertLessEqual((offset+16)*4,min(blocks,ib+2)*pitch)

    def test_four_token_routes(self):
        src=Path(__file__).parent/'build/dense/pair.cpp'
        if not src.exists():self.skipTest('build the dense kernel first')
        base=specialize(src.read_text(),'blocksteps')
        code=specialize(src.read_text(),'four')
        self.assertEqual(code.count('if(nt<=32)'),2)
        self.assertEqual(code.count('c < 4; ++c'),base.count('c < 4; ++c')+2)
        self.assertEqual(code.count('c < NT * NW'),base.count('c < NT * NW'))
        self.assertIn('r1 = i1;',code)
        import random
        rng=random.Random(781)
        for n in (2,3,4):
            for _ in range(100):
                experts={}
                for token in range(n):
                    for slot,expert in enumerate(rng.sample(range(10),8)):
                        experts.setdefault(expert,[]).append((slot,token))
                for rows in experts.values():
                    self.assertLessEqual(len(rows),4)
                    self.assertTrue(all(s==s%8 and t<4 for s,t in rows))

    def test_prompt_q6(self):
        import build_prompt_q6
        src=Path(__file__).parent/'build/reuse/fused-gemm-esimd.cpp'
        if not src.exists():self.skipTest('build reuse first')
        code=build_prompt_q6.specialize(src.read_text())
        self.assertIn('std::is_same_v<Sl,slice<16,true>>',code)
        self.assertIn('if(!transposed)',code)
        self.assertIn('KS==1 && !AOS ? 8 : 1',code)
        for k in (512,2048):
            order=[base+i for base in range(0,k//32,8) for i in range(8)]
            self.assertEqual(order,list(range(k//32)))

    def test_prompt_pitch(self):
        from dense_prompt import producer,consumer
        root=Path(__file__).parent
        packed=producer((root/'prompt_pack.inc').read_text())
        self.assertIn('col>=active[256]',packed)
        self.assertIn('(char*)dst,map,-8,',packed)
        for width in range(13,513):
            routes=8*width
            pitch=((routes+15)//16)*16+32
            self.assertEqual(pitch%16,0)
            self.assertLess(routes-1+32,pitch)
        src=root/'build/prompt-q6/fused-gemm-esimd.cpp'
        if src.exists():
            out=consumer(src.read_text())
            self.assertIn('dst_rows.ne1==-8 ? tile.n0 : t * BN',out)

class FoldBias(TestCase):
    def test_formula(self):
        import struct
        def f(x):return struct.unpack('f',struct.pack('f',x))[0]
        for base in (2**-24,0.0039043426513671875,1.0,65504.0):
            for scale in range(-128,128):
                d=f(base*scale)
                for q in range(64):
                    self.assertEqual(f((q-32)*d),f(f(q*d)-f(32*d)))
    def test_specialization(self):
        root=Path(__file__).resolve().parent
        src=root/'build/dense/pair.cpp'
        if not src.exists():self.skipTest('need generated pair kernel')
        out=specialize(src.read_text(),'foldbias')
        self.assertIn('d0,d0*32.0f,d1,d1*32.0f',out)
        self.assertEqual(out.count('static_assert(KPB==8 && KS==1)'),2)
        self.assertEqual(backend_path({'foldbias':True,'dense_prompt':True}).parent.name,'post-foldbias')

class JointQL(TestCase):
    def test_plane_addresses(self):
        for k in (512,2048):
            pitch=k//2
            for ib in range(k//256):
                for h in (0,1):
                    for row in range(16):
                        start=row*pitch+ib*128+h*64
                        for j in range(4):
                            for word in range(8):
                                addr=start+4*((j%2)*8+word)
                                old=row*pitch+ib*128+32*(2*h+j%2)+word*4
                                self.assertEqual(addr,old)
                                self.assertLess(addr,(row+1)*pitch)
        self.assertEqual(backend_path(dict(rolling_conv=True,jointql=True)).parent.name,'post-jointql')
