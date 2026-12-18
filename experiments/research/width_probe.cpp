// Diagnostic only. Propose saved tokens to measure the actual verifier cost.
#include <vector>
#include <cstdlib>
#include <fstream>
struct common_ngram_simple_config;
std::vector<int> common_ngram_simple_draft(const common_ngram_simple_config &,
        const std::vector<int> &tokens, int sampled) {
    const auto path=std::getenv("Q4_DIAGNOSTIC");
    if (!path) return {};
    std::ifstream in(path);
    int id, span;
    if (!(in>>id>>span) || span<1 || span>128) return {};
    static thread_local int prev=-1;
    static thread_local size_t base;
    if (prev!=id) { prev=id; base=tokens.size(); }
    if (tokens.size()<base) return {};
    const size_t offset=tokens.size()-base;
    int x;
    for (size_t i=0;i<=offset;++i) if (!(in>>x)) return {};
    // Continue replay after a mismatch to measure verifier calls at fixed widths.
    std::vector<int> draft;
    while ((int)draft.size()<span && in>>x) draft.push_back(x);
    return draft;
}
