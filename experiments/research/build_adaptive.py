from pathlib import Path
import shlex,subprocess,sys
p=Path(__file__).resolve().parent
tree=p.parents[1]/'qwen4-35b-a3b'
cwd=tree/'build-indexer/common'
obj=Path('CMakeFiles/llama-common.dir')
s=(tree/'llama-indexer/common/speculative.cpp').read_text()
start=s.index('struct common_speculative_impl_draft_mtp :')
end=s.index('struct common_speculative_impl_ngram_simple',start)
body=s[start:end]
def patch(old,new):
    global body
    assert body.count(old)==1,old
    body=body.replace(old,new)
patch('        std::vector<bool> drafting(n_seq);','''        std::vector<bool> drafting(n_seq);
        // Local to a single draft. No state crosses requests or sequences.
        std::vector<double> survival(n_seq, 1.0);
        static const double cutoff = std::atof(std::getenv("Q4_SURVIVAL") ? std::getenv("Q4_SURVIVAL") : "0.6");''')
patch('                if (params.n_max <= (int) result.size()) {','''                // The current proposal has already been paid for. Always verify it.
                // On greedy drafting, decide whether to buy another token.
                bool stop = false;
                if (!dp.result_q && !chain_heads && !is_mem_shared) {
                    const double probability = cur_p->data[0].p;
                    survival[seq_id] *= probability;
                    const int length = (int) result.size();
                    if (length >= 3 && survival[seq_id] < cutoff) stop = true;
                    if (stop || length >= params.n_max) {
                        std::fprintf(stderr,"q4_draft %d %.4f\\n", length, survival[seq_id]);
                    }
                }
                if (stop || params.n_max <= (int) result.size()) {''')
patch("    std::vector<int32_t> verify_h_rows;", """    std::vector<int32_t> verify_h_rows;
    std::vector<int> streak;""")
patch("        verify_h_rows.assign(n_seq, 0);","""        verify_h_rows.assign(n_seq, 0);
        streak.assign(n_seq,0);""")
patch("    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {","""    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        streak[seq_id]=0;""")
patch("        const int32_t n_rows = verify_h_rows[seq_id];","""        const int32_t n_rows = verify_h_rows[seq_id];
        streak[seq_id] = n_accepted >= 3 && n_accepted + 1 == n_rows ? std::min(1000, streak[seq_id]+1) : 0;""")
patch("                    if (length >= 3 && survival[seq_id] < cutoff) stop = true;","""                    static const int needed = std::atoi(std::getenv("Q4_STREAK") ? std::getenv("Q4_STREAK") : "0");
                    static const double early = std::atof(std::getenv("Q4_EARLY") ? std::getenv("Q4_EARLY") : "0");
                    if (length < 3 && survival[seq_id]<early) stop = true;
                    if (length >= 3 && (streak[seq_id]<needed || survival[seq_id]<cutoff)) stop = true;""")
patch("        streak[seq_id] = n_accepted",r"""        if (std::getenv("Q4_TRACE_ACCEPT")) {
            std::fprintf(stderr,"q4_verified %d %d\n", n_rows-1, (int)n_accepted);
        }
        streak[seq_id] = n_accepted""")
out=p/('build/early' if '--early' in sys.argv else 'build/adaptive')
if '--burst' in sys.argv:
    out=p/'build/burst'
    patch("                    if (length >= 3 && (streak[seq_id]<needed || survival[seq_id]<cutoff)) stop = true;",r"""                    // For short requests an acceptance history may never develop.
                    // Permit a high-confidence prefix to extend the current block only.
                    static const double burst = std::atof(std::getenv("Q4_BURST") ? std::getenv("Q4_BURST") : "2");
                    if (length == 3 && streak[seq_id]<needed) {
                        if (survival[seq_id] >= burst) {
                            std::fprintf(stderr,"q4_burst %.9f\n",survival[seq_id]);
                        } else stop = true;
                    }
                    if (length >= 3 && survival[seq_id]<cutoff) stop = true;""")
if '--ladder' in sys.argv:
    assert '--burst' in sys.argv and '--fuse' not in sys.argv and '--rank-trace' not in sys.argv
    # Keep greedy verification on the fast 4/8/12-row paths. Halfway
    # through a block the next proposal is cheap relative to launching
    # a new full target pass. No changes to target sampling or logits.
    patch('                    if (length >= 3 && survival[seq_id]<cutoff) stop = true;',r'''                    if (length==3 && survival[seq_id]<cutoff) stop=true;
                    if (length==7) {
                        static const double second=std::atof(std::getenv("Q4_SECOND"));
                        std::fprintf(stderr,"q4_ladder %.9f\n",survival[seq_id]);
                        if (survival[seq_id]<second) stop=true;
                    }''')
    out=p/'build/ladder'
if '--suffix' in sys.argv:
    assert out==p/'build/ladder'
    import suffix_patch
    suffix_patch.apply(patch)
    # The include precedes the translation unit, outside the MTP class.
    body_prefix=(p/'suffix.hpp').read_text().replace('#pragma once','')
    s=body_prefix+s
    start+=len(body_prefix)
    end+=len(body_prefix)
    out=p/'build/suffix'
    if '--sustained' in sys.argv:
        patch('mode==2 && length==1 && probability>=0.98',
              'mode==3 && length==1 && probability>=0.98 && streak[seq_id]>=1')
        patch('mode==1?8:12,11','mode==1?8:16,11')
        out=p/'build/sustained'
if '--calibrate' in sys.argv:
    assert out==p/'build/ladder'
    import rank_patch
    rank_patch.apply(patch)
    out=p/'build/calibrate'
if '--rank-trace' in sys.argv:
    assert '--burst' in sys.argv and '--fuse' not in sys.argv
    import rank_patch
    rank_patch.apply(patch)
    out=p/'build/rank-trace'
if '--fuse' in sys.argv:
    import fuse_patch
    fuse_patch.apply(patch)
    s='#include <unistd.h>\n'+s[:start]+body+s[end:]
    start=end=0
    body=''
    out=p/'build/fuse'
if '--learned-stop' in sys.argv:
    assert out in (p/'build/ladder',p/'build/sustained')
    import draft_stop
    out=p/'build'/('learned-reuse' if out.name=='sustained' else 'learned-stop')
    out.mkdir(exist_ok=True)
    if '--middle' in sys.argv:
        assert out.name=='learned-reuse'
        import middle_widths
        out=p/'build/middle'
        out.mkdir(exist_ok=True)
        middle_widths.apply(patch)
    if '--extension' in sys.argv:
        assert out.name=='learned-reuse'
        out=p/'build'/('selective' if '--selective' in sys.argv else 'rowcarry' if '--row-arm' in sys.argv else 'carry' if '--carry' in sys.argv else 'extension')
        out.mkdir(exist_ok=True)
        import extension_patch
        extension_patch.apply(patch,out)
        if '--carry' in sys.argv:
            import carry_patch
            carry_patch.apply(patch)
            if '--row-arm' in sys.argv:
                patch('                    const double probability = cur_p->data[0].p;', '''                    if(result.size()==1)std::rename(std::getenv("Q4_ROW_READY"),std::getenv("Q4_ROW_ARM"));
                    const double probability = cur_p->data[0].p;''')
    if '--opportunity' in sys.argv:
        assert out.name=='learned-reuse'
        out=p/'build/opportunity'
        out.mkdir(exist_ok=True)
        import rank_patch
        rank_patch.apply(patch)
        patch('                    if (dp.prompt && params.n_max==11', '''                    static bool explore=false;
                    if(length==1){
                        auto file=std::fopen(std::getenv("Q4_EXPLORE"),"r");
                        explore=file!=nullptr;
                        if(file)std::fclose(file);
                    }
                    if(explore)stop=length>=7;
                    if (!explore && dp.prompt && params.n_max==11''')
    draft_stop.apply(patch,out)
out.mkdir(exist_ok=True,parents=True)
(out/'speculative.cpp').write_text('#include <cstdio>\n#include <cstdlib>\n'+s[:start]+body+s[end:])
flags=[]
for line in (cwd/obj/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'): flags+=shlex.split(line.split(' = ')[1])
cmd=shlex.split((cwd/obj/'link.txt').read_text())
subprocess.run([cmd[0],*flags,'-c',out/'speculative.cpp','-o',out/'speculative.o'],cwd=cwd,check=True)
cmd[cmd.index(str(obj/'sampling.cpp.o'))]=p/'build/sampling.o'
cmd[cmd.index(str(obj/'speculative.cpp.o'))]=out/'speculative.o'
cmd[cmd.index('-o')+1]=out/'libllama-common.so.1'
subprocess.run([x for x in cmd if not str(x).startswith('-Wl,--dependency-file')],cwd=cwd,check=True)
