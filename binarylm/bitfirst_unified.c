// bitfirst_unified.c — single-file C++20 (ATen/libtorch) engine, CPU + CUDA.
//
// Fresh all-dense bit-first unified byte model.  One implementation contains:
//   * raw bytes -> MSB-first bits (no tokenizer),
//   * BitFirstCore: gated causal depthwise conv + exact chunkwise gated linear
//     attention + SwiGLU MLP with conditional bit head,
//   * fresh NoToken / ByTe causal feeders + symbiotic fusion head,
//   * ActiveConceptLexicon hierarchical definition memory with active writes,
//   * from-noise bit-reversal mirroring curriculum,
//   * self-corpus then alternating self / WordNet training, batched BPB eval,
//   * native causal online mixer / Bayesian mixture / online n-gram expert
//     salvaged from sscf_unified.py,
//   * AdamW with checkpointed optimizer state and raw BFCU2 checkpoint I/O,
//   * JSONL self-corpus and WordNet dictionary raw corpus preparation,
//   * native v74 adapter: direct LibTorch .pt checkpoint loading, exact
//     BitFirstUnifiedLM v5 C++ forward (BitFirstCore, NT/ByTe feeders, dense
//     long-context branch, deep/temporal fusion, dual definition memories,
//     ActiveConceptLexicon), cached retrieval eval, and v74 Bayesian/online
//     residual postprocess.
//
// Build CPU:
//   g++ -O3 -march=native -std=c++20 -x c++ binarylm/bitfirst_unified.c \
//     -o bitfirst_unified \
//     -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
//     -L$TORCH/lib -Wl,-rpath,$TORCH/lib \
//     -ltorch -ltorch_cpu -lc10 -D_GLIBCXX_USE_CXX11_ABI=1 -pthread -lz
// Build GPU: add -ltorch_cuda -lc10_cuda (requires CUDA-enabled Torch; base
// inference/training needs no CUDA toolkit headers because CUDA availability
// is probed at runtime through ATen).  Optional CUDA-graph training
// (v74-train --cuda-graph) additionally compiles with
// -DBITFIRST_CUDA_GRAPH and needs the CUDA runtime headers pulled in by
// ATen/cuda/CUDAGraph.h (a system toolkit or the minimal compile shim used by
// bitfirst_modal_bench.py for pip cu13 wheels without crt headers).  If
// libz-dev is absent but libz.so.1 exists, link with
// -L/usr/lib/x86_64-linux-gnu -Wl,-l:libz.so.1 instead of -lz.
//
// v74-train speed flags: --amp --amp-dtype fp16, --tf32 --fast-scan
// --fast-fusion, --cuda-graph (static-shape expand-scope replay of
// forward+loss+zero_grad+backward; requires --no-dropout and no live concept
// writes), --no-approx-concept.  Balanced clustered concept retrieval is on
// by default during training; eval/generation keep exact retrieval.
//
// Modes: selftest | prepare-self | prepare-wordnet | inspect | train | eval |
//        write-lexicon | v74-inspect | v74-convert | v74-export-pt |
//        v74-expand | v74-parity | v74-eval | v74-write-defmem |
//        v74-write-lexicon | v74-train | v74-generate | v74-build-retrieval |
//        v74-build-hier-memory | v74-consolidate | v74-curate-corpus |
//        text-to-raw | raw-to-text
// (inspect/eval automatically route to v74-inspect/v74-eval when given a .pt
// checkpoint or a C++ v74 raw checkpoint via --checkpoint or --resume).
// v74 expansion is budget capped at 500,000,000 parameters.  The default
// "symbiotic" architecture adds: three parallel intake encoders (bit / hex /
// byte analytic features -> zero-init gated SwiGLU expansion tower), a layered
// word->definition->metadata memory bank stored in weight tensors, and a
// zero-init readout (full v74 -> 499,879,880 params, 120,120 spare).  The
// legacy "gelu" arch fits 6 zero-init residual blocks (499,255,126 params).

#include <torch/torch.h>
#include <torch/csrc/jit/serialization/import_read.h>
#include <caffe2/serialize/inline_container.h>
#include <ATen/autocast_mode.h>
#ifdef BITFIRST_CUDA_GRAPH
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include <ATen/ops/linear.h>
#include <ATen/ops/conv1d.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/softplus.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <thread>

using torch::Tensor;
using std::string;
using std::vector;

// ---- embedded retrieval kernel: v74retr_corpus ----
namespace v74retr_corpus {

using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
static int sscf_corpus_context_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_alphas, const double* alphas,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    vector<vector<float>> probs(n_alphas, vector<float>((size_t)NB * 256, 1.0f / 256.0f));
    vector<int32_t> meta((size_t)NB, 0);
    vector<uint64_t> pow257(256); pow257[0] = 1;
    for (int i = 1; i < 256; i++) pow257[i] = pow257[i-1] * 257ULL;
    long long limit = clen - holdout;
    struct OrderData {
        int L = 0, nk = 0;
        vector<int> qid;
        vector<uint32_t> counts;
        vector<int> tot, dist;
    };
    vector<OrderData> OD(n_orders);
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            uint64_t h = 0; const uint8_t* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) od.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                    if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
                }
            }
            od.tot.assign(nk, 0); od.dist.assign(nk, 0);
            for (int id = 0; id < nk; id++) {
                uint32_t* cnt = &od.counts[(size_t)id * 256];
                uint32_t tot = 0; int dist = 0;
                for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
                od.tot[id] = (int)tot; od.dist[id] = dist;
            }
        }
        OD[oi] = std::move(od);
    }
    for (int oi = 0; oi < n_orders; oi++) {
        OrderData& od = OD[oi];
        int L = od.L; if (od.nk == 0) continue;
        for (long long idx = 0; idx < NB; idx++) {
            int id = od.qid[idx]; if (id < 0) continue;
            uint32_t* cnt = &od.counts[(size_t)id * 256];
            uint32_t tot = (uint32_t)od.tot[id]; if (tot == 0) continue;
            int dist = od.dist[id];
            for (int c = 0; c < n_alphas; c++) {
                float* p = &probs[c][idx * 256];
                double al = alphas[c] < 0.0 ? (-alphas[c]) * (double)dist : alphas[c];
                double inv = 1.0 / ((double)tot + al);
                for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[idx] = (int32_t)((L << 24) | cval);
        }
    }
    size_t ob = 0;
    for (int c = 0; c < n_alphas; c++) {
        for (int b = 0; b < N; b++) {
            for (int i = 0; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                if (i == 0) { for (int bit = 0; bit < 8; bit++) out_bits[ob + idx*8 + bit] = 0.0f; continue; }
                const float* p = &probs[c][idx * 256];
                double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v+1] = cs[v] + (double)p[v];
                int y = calib[idx]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[ob + idx * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
        }
        ob += (size_t)NB * 8;
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

static inline bool sscf_is_bnd(unsigned char c) {
    return c==' '||c=='\n'||c=='\r'||c=='\t'||c=='.'||c==','||c==';'||c==':'||c=='!'||c=='?'||c=='('||c==')'||c=='['||c==']'||c=='{'||c=='}'||c=='<'||c=='>'||c=='"';
}
static inline uint64_t sscf_hash_range(const uint8_t* s, int a, int b) {
    uint64_t h = 0; for (int i = a; i < b; i++) h = h * 257ULL + (uint64_t)s[i] + 1ULL; return h;
}
static int sscf_corpus_word_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_betas, const double* betas, float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * T + 10);
    vector<int> qid((size_t)NB, -1);
    vector<uint8_t> q_lens((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        const uint8_t* s = &calib[(size_t)b * T];
        for (int i = 1; i < T; i++) {
            int a = i;
            while (a > 0 && i - a < K && !sscf_is_bnd(s[a-1])) a--;
            if (a == i) continue;
            uint64_t h = sscf_hash_range(s, a, i);
            auto it = mp.find(h); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
            qid[(size_t)b * T + i] = id;
            q_lens[(size_t)b * T + i] = (uint8_t)min(K, i - a);
        }
    }
    int nk = (int)mp.size();
    if (nk == 0) return 3;
    const uint32_t BM = (1u << 23); vector<uint64_t> bloom((BM + 63) / 64, 0);
    auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
    for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
    vector<uint32_t> counts((size_t)nk * 256, 0);
    long long limit = clen - holdout;
    long long word_start = 0;
    for (long long pos = 0; pos < limit; pos++) {
        int a = (int)max<long long>(word_start, pos - K);
        if (a < (int)pos) {
            bool bad = (pos >= ex_lo && word_start < ex_hi) || (word_start >= ex_lo && word_start < ex_hi);
            if (!bad) {
                uint64_t h = sscf_hash_range(corpus.data(), a, (int)pos);
                uint32_t x = bh(h);
                if (bloom[x >> 6] & (1ULL << (x & 63))) {
                    auto it = mp.find(h);
                    if (it != mp.end()) counts[(size_t)it->second * 256 + corpus[pos]]++;
                }
            }
        }
        if (sscf_is_bnd(corpus[pos])) word_start = pos + 1;
    }
    vector<int32_t> meta((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        for (int i = 1; i < T; i++) {
            int id = qid[(size_t)b * T + i]; if (id < 0) continue;
            uint32_t* cnt = &counts[(size_t)id * 256];
            uint32_t tot = 0; for (int k = 0; k < 256; k++) tot += cnt[k];
            if (tot == 0) continue;
            uint64_t cum[257]; cum[0] = 0; for (int k = 0; k < 256; k++) cum[k+1] = cum[k] + cnt[k];
            int y = calib[(size_t)b * T + i]; int pfx = 0; double m0s[8], m1s[8];
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                m0s[bit] = (double)(cum[mid] - cum[lo]); m1s[bit] = (double)(cum[hi] - cum[mid]);
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
            for (int bi = 0; bi < n_betas; bi++) {
                double beta = betas[bi]; int pf = 0;
                for (int bit = 0; bit < 8; bit++) {
                    double p1 = (m1s[bit] + beta) / (m0s[bit] + m1s[bit] + 2.0 * beta);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[(size_t)bi * NB * 8 + ((size_t)b * T + i) * 8 + bit] = (float)full;
                    pf = (pf << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[(size_t)b * T + i] = (int32_t)(((int)q_lens[(size_t)b * T + i] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

static inline uint64_t sscf_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
struct SscfWBState {
    uint64_t prev_hash = 0, cur_hash = 0;
    int cur_len = 0, ring_pos = 0;
    long long cur_start = 0, prev_start = 0, prev_end = 0;
    bool active = false;
    uint8_t ring[64];
};
static inline void sscf_wb_advance(SscfWBState& st, uint8_t c, long long pos, int K, uint64_t powK1) {
    if (sscf_is_bnd(c)) {
        if (st.active) { st.prev_hash = st.cur_hash; st.prev_start = st.cur_start; st.prev_end = pos; }
        st.active = false; st.cur_hash = 0; st.cur_len = 0; st.ring_pos = 0;
    } else {
        if (!st.active) { st.active = true; st.cur_hash = 0; st.cur_len = 0; st.ring_pos = 0; st.cur_start = pos; }
        if (st.cur_len < K) {
            st.ring[st.ring_pos] = c; st.ring_pos = (st.ring_pos + 1) % K; st.cur_len++;
            st.cur_hash = st.cur_hash * 257ULL + (uint64_t)c + 1ULL;
        } else {
            uint8_t old = st.ring[st.ring_pos];
            st.ring[st.ring_pos] = c; st.ring_pos = (st.ring_pos + 1) % K;
            st.cur_hash = (st.cur_hash - (uint64_t)(old + 1) * powK1) * 257ULL + (uint64_t)c + 1ULL;
        }
    }
}
static inline uint64_t sscf_wb_key(const SscfWBState& st) {
    return sscf_mix64(st.prev_hash) ^ (sscf_mix64(st.cur_hash + 0x517cc1b727220a95ULL) +
           0x9e3779b97f4a7c15ULL + ((st.prev_hash << 6) ^ (st.cur_hash >> 2)));
}
static int sscf_corpus_word_bigram_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_betas, const double* betas, float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    uint64_t powK1 = 1; for (int i = 0; i < K - 1; i++) powK1 *= 257ULL;
    unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * T + 10);
    vector<int> qid((size_t)NB, -1);
    vector<uint8_t> q_plen((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        SscfWBState st;
        const uint8_t* s = &calib[(size_t)b * T];
        if (T > 0) sscf_wb_advance(st, s[0], 0, K, powK1);
        for (int i = 1; i < T; i++) {
            if (st.prev_hash != 0 || st.cur_hash != 0) {
                uint64_t key = sscf_wb_key(st);
                auto it = mp.find(key); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
                qid[(size_t)b * T + i] = id;
                q_plen[(size_t)b * T + i] = (uint8_t)min(16, st.cur_len);
            }
            sscf_wb_advance(st, s[i], i, K, powK1);
        }
    }
    int nk = (int)mp.size();
    if (nk == 0) return 3;
    const uint32_t BM = (1u << 23); vector<uint64_t> bloom((BM + 63) / 64, 0);
    auto bh = [&](uint64_t x) { return (uint32_t)(sscf_mix64(x) & (BM - 1)); };
    for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
    vector<uint32_t> counts((size_t)nk * 256, 0);
    long long limit = clen - holdout;
    {
        SscfWBState st;
        for (long long pos = 0; pos < limit; pos++) {
            if ((st.prev_hash != 0 || st.cur_hash != 0) && pos >= 1) {
                long long a = st.active ? max<long long>(st.cur_start, pos - (long long)K) : pos;
                bool bad = (pos >= ex_lo && pos < ex_hi)
                    || (pos > ex_lo && a < ex_hi && st.active)
                    || (st.prev_end > ex_lo && st.prev_start < ex_hi);
                if (!bad) {
                    uint64_t key = sscf_wb_key(st);
                    uint32_t x = bh(key);
                    if (bloom[x >> 6] & (1ULL << (x & 63))) {
                        auto it = mp.find(key);
                        if (it != mp.end()) counts[(size_t)it->second * 256 + corpus[pos]]++;
                    }
                }
            }
            sscf_wb_advance(st, corpus[pos], pos, K, powK1);
        }
    }
    vector<int32_t> meta((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        for (int i = 1; i < T; i++) {
            int id = qid[(size_t)b * T + i]; if (id < 0) continue;
            uint32_t* cnt = &counts[(size_t)id * 256];
            uint32_t tot = 0; for (int k = 0; k < 256; k++) tot += cnt[k];
            if (tot == 0) continue;
            uint64_t cum[257]; cum[0] = 0; for (int k = 0; k < 256; k++) cum[k+1] = cum[k] + cnt[k];
            int y = calib[(size_t)b * T + i]; int pfx = 0; double m0s[8], m1s[8];
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                m0s[bit] = (double)(cum[mid] - cum[lo]); m1s[bit] = (double)(cum[hi] - cum[mid]);
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
            for (int bi = 0; bi < n_betas; bi++) {
                double beta = betas[bi];
                for (int bit = 0; bit < 8; bit++) {
                    double p1 = (m1s[bit] + beta) / (m0s[bit] + m1s[bit] + 2.0 * beta);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[(size_t)bi * NB * 8 + ((size_t)b * T + i) * 8 + bit] = (float)full;
                }
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[(size_t)b * T + i] = (int32_t)(((int)q_plen[(size_t)b * T + i] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

// ---------- word prefix / bigram / trigram hierarchical scanner (v2) ----------
static inline uint64_t sscf_v2_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline bool sscf_v2_is_sep(uint8_t c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}
struct SscfV2WState {
    uint64_t cur = 0, prev1 = 0, prev2 = 0, prev3 = 0;
    int tok_len = 0;
    long long cur_start = 0, prev1_start = 0, prev2_start = 0, prev3_start = 0;
    bool has_prev1 = false, has_prev2 = false, has_prev3 = false;
    void step(uint8_t c, long long pos, int K) {
        if (sscf_v2_is_sep(c)) {
            if (tok_len > 0) {
                prev3 = prev2; prev3_start = prev2_start; has_prev3 = has_prev2;
                prev2 = prev1; prev2_start = prev1_start; has_prev2 = has_prev1;
                prev1 = cur; prev1_start = cur_start; has_prev1 = true;
                cur = 0; tok_len = 0;
            }
        } else {
            if (tok_len == 0) cur_start = pos;
            if (tok_len < K) {
                cur = cur * 257ULL + (uint64_t)c + 1ULL;
                tok_len++;
            }
        }
    }
    bool key_prefix(uint64_t& key, long long& start) const {
        if (tok_len == 0) return false;
        key = cur; start = cur_start; return true;
    }
    bool key_bigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1) return false;
        key = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL) ^
              (sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2)));
        start = has_prev1 ? prev1_start : cur_start;
        return true;
    }
    bool key_trigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2) return false;
        uint64_t h2 = sscf_v2_mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = sscf_v2_mix64(h2 ^ (h1 * 0x9e3779b97f4a7c15ULL) ^ (h0 + ((h2 << 7) ^ (h1 >> 3))));
        start = has_prev2 ? prev2_start : (has_prev1 ? prev1_start : cur_start);
        return true;
    }
    bool key_fourgram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2 && !has_prev3) return false;
        uint64_t h3 = sscf_v2_mix64(prev3 + 0x369dea0f31a53f85ULL);
        uint64_t h2 = sscf_v2_mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = sscf_v2_mix64(h3 ^ (h2 * 0x9e3779b97f4a7c15ULL) ^
                            (h1 + ((h3 << 5) ^ (h2 >> 3))) ^ (h0 + ((h1 << 7) ^ (h3 >> 2))));
        start = has_prev3 ? prev3_start : (has_prev2 ? prev2_start : (has_prev1 ? prev1_start : cur_start));
        return true;
    }
};
struct SscfV2Counts {
    vector<int> qid;
    vector<uint32_t> counts;
    vector<int> tot, dist;
    int nk = 0;
};
static int sscf_corpus_wordngram_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_models, const double* model_params,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    long long limit = clen - holdout;
    if (K <= 0) K = 1; if (K > 64) K = 64;
    vector<vector<uint64_t>> qkeys(4, vector<uint64_t>(NB, 0));
    vector<vector<uint8_t>> qvalid(4, vector<uint8_t>(NB, 0));
    vector<uint8_t> q_len((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        SscfV2WState st;
        const uint8_t* s = &calib[(size_t)b * T];
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            uint64_t key; long long start;
            if (st.key_prefix(key, start)) { qkeys[0][idx] = key; qvalid[0][idx] = 1; }
            if (st.key_bigram(key, start)) { qkeys[1][idx] = key; qvalid[1][idx] = 1; }
            if (st.key_trigram(key, start)) { qkeys[2][idx] = key; qvalid[2][idx] = 1; }
            if (st.key_fourgram(key, start)) { qkeys[3][idx] = key; qvalid[3][idx] = 1; }
            q_len[idx] = (uint8_t)min(K, st.tok_len);
            st.step(s[i], i, K);
        }
    }
    vector<SscfV2Counts> CT(4);
    for (int ti = 0; ti < 4; ti++) {
        SscfV2Counts ct;
        ct.qid.assign(NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)NB * 2);
        for (long long idx = 0; idx < NB; idx++) {
            if (!qvalid[ti][idx]) continue;
            uint64_t key = qkeys[ti][idx];
            auto it = mp.find(key); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
            ct.qid[idx] = id;
        }
        int nk = (int)mp.size(); ct.nk = nk;
        ct.counts.assign((size_t)nk * 256, 0);
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)(sscf_v2_mix64(x) & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            SscfV2WState st;
            for (long long pos = 0; pos < limit; pos++) {
                uint64_t key; long long start = pos; bool valid = false;
                if (ti == 0) valid = st.key_prefix(key, start);
                else if (ti == 1) valid = st.key_bigram(key, start);
                else if (ti == 2) valid = st.key_trigram(key, start);
                else valid = st.key_fourgram(key, start);
                if (valid) {
                    bool bad = (pos >= ex_lo && pos < ex_hi) || (pos > ex_lo && start < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(key);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(key);
                            if (it != mp.end()) ct.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                }
                st.step(corpus[pos], pos, K);
            }
        }
        ct.tot.assign(nk, 0); ct.dist.assign(nk, 0);
        for (int id = 0; id < nk; id++) {
            uint32_t* cnt = &ct.counts[(size_t)id * 256];
            uint32_t tot = 0; int dist = 0;
            for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
            ct.tot[id] = (int)tot; ct.dist[id] = dist;
        }
        CT[ti] = std::move(ct);
    }
    vector<float> unigram(256);
    {
        vector<double> ug(256, 0.5);
        for (long long pos = 0; pos < limit; pos++) {
            bool bad = (pos >= ex_lo && pos < ex_hi);
            if (!bad) ug[corpus[pos]] += 1.0;
        }
        double s = 0; for (double v : ug) s += v;
        for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / s);
    }
    vector<int32_t> meta((size_t)NB, 0);
    vector<float> p(256);
    for (int b = 0; b < N; b++) {
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            if (i == 0) {
                for (int mi = 0; mi < n_models; mi++)
                    for (int bit = 0; bit < 8; bit++)
                        out_bits[(size_t)mi * NB * 8 + idx * 8 + bit] = 0.0f;
                continue;
            }
            for (int v = 0; v < 256; v++) p[v] = unigram[v];
            uint32_t best_cnt = 0;
            int nsnap = min(4, max(1, n_models));
            vector<vector<float>> snap(nsnap, vector<float>(256));
            for (int mi = 0; mi < nsnap; mi++) for (int v = 0; v < 256; v++) snap[mi][v] = p[v];
            for (int ti = 0; ti < 4; ti++) {
                const SscfV2Counts& ct = CT[ti];
                int id = ct.qid[idx];
                if (id >= 0) {
                    int tot = ct.tot[id];
                    if (tot > 0) {
                        int dist = ct.dist[id];
                        const uint32_t* cnt = &ct.counts[(size_t)id * 256];
                        double prm = (model_params && ti < n_models) ? model_params[ti] : -4.0;
                        double al = prm < 0.0 ? (-prm) * (double)dist : prm;
                        double inv = 1.0 / ((double)tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
                        best_cnt = (uint32_t)tot;
                    }
                }
                if (ti < nsnap) for (int v = 0; v < 256; v++) snap[ti][v] = p[v];
            }
            int y = calib[idx];
            for (int mi = 0; mi < n_models; mi++) {
                const vector<float>& q = snap[min(mi, nsnap - 1)];
                double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v + 1] = cs[v] + (double)q[v];
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[(size_t)mi * NB * 8 + idx * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = best_cnt > 0xffffff ? 0xffffff : best_cnt;
            meta[idx] = (int32_t)(((int)q_len[idx] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}


static int sscf_corpus_context_matrix_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_channels, const double* alpha_matrix,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    vector<vector<float>> probs(n_channels, vector<float>((size_t)NB * 256, 1.0f / 256.0f));
    vector<int32_t> meta((size_t)NB, 0);
    int max_order = 1;
    for (int oi = 0; oi < n_orders; oi++) if (orders[oi] > max_order) max_order = orders[oi];
    if (max_order < 256) max_order = 256; else max_order = min(max_order + 1, 4096);
    vector<uint64_t> pow257(max_order); pow257[0] = 1;
    for (int i = 1; i < max_order; i++) pow257[i] = pow257[i-1] * 257ULL;
    long long limit = clen - holdout;
    struct OrderData {
        int L = 0, nk = 0;
        vector<int> qid;
        vector<uint32_t> counts;
        vector<int> tot, dist;
    };
    vector<OrderData> OD(n_orders);
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T || L >= max_order) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            uint64_t h = 0; const uint8_t* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) od.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                    if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
                }
            }
            od.tot.assign(nk, 0); od.dist.assign(nk, 0);
            for (int id = 0; id < nk; id++) {
                uint32_t* cnt = &od.counts[(size_t)id * 256];
                uint32_t tot = 0; int dist = 0;
                for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
                od.tot[id] = (int)tot; od.dist[id] = dist;
            }
        }
        OD[oi] = std::move(od);
    }
    for (int oi = 0; oi < n_orders; oi++) {
        OrderData& od = OD[oi];
        int L = od.L; if (od.nk == 0) continue;
        for (long long idx = 0; idx < NB; idx++) {
            int id = od.qid[idx]; if (id < 0) continue;
            uint32_t* cnt = &od.counts[(size_t)id * 256];
            uint32_t tot = (uint32_t)od.tot[id]; if (tot == 0) continue;
            int dist = od.dist[id];
            for (int c = 0; c < n_channels; c++) {
                double raw = alpha_matrix[(size_t)c * n_orders + oi];
                double al = raw < 0.0 ? (-raw) * (double)dist : raw;
                if (al < 0.0) al = 0.0;
                double inv = 1.0 / ((double)tot + al);
                float* p = &probs[c][(size_t)idx * 256];
                for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[idx] = (int32_t)((L << 24) | cval);
        }
    }
    size_t ob = 0;
    for (int c = 0; c < n_channels; c++) {
        for (long long idx = 0; idx < NB; idx++) {
            if ((idx % T) == 0) { for (int bit = 0; bit < 8; bit++) out_bits[ob + (size_t)idx*8 + bit] = 0.0f; continue; }
            const float* p = &probs[c][(size_t)idx * 256];
            double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v+1] = cs[v] + (double)p[v];
            int y = calib[idx]; int pfx = 0;
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                double full = log(p1 / (1.0 - p1)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                out_bits[ob + (size_t)idx * 8 + bit] = (float)full;
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
        }
        ob += (size_t)NB * 8;
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}


// ---------- causal BM25 passage retrieval + local word/char retrieval model ----------
static inline bool sscf_rag_sep(u8 c) { return c <= 32; }
static inline u64 sscf_rag_mix(u64 x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }
static inline u64 sscf_rag_thash(const u8* p, int a, int b) {
    u64 h = 1469598103934665603ULL;
    for (int i = a; i < b; i++) { h ^= (u64)p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}
static int sscf_corpus_rag_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int group_rows, int chunk_bytes, int win_bytes, int topk, double neg_word,
    float* out_bits, int* out_meta) {
    const int NCH = 3;
    long long NB = (long long)N * T;
    for (long long i = 0; i < (long long)NCH * NB * 8; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    const int P = 512, STRIDE = 512;
    long long n_docs_total = clen / STRIDE;
    long long limit = clen - holdout;
    auto is_sep_r = [](u8 c) { return sscf_rag_sep(c); };
    auto thash = [](const u8* p, int a, int b) -> u64 { return sscf_rag_thash(p, a, b); };
    auto mix = [](u64 x) -> u64 { return sscf_rag_mix(x); };
    struct WSt {
        u64 cur = 0, prev1 = 0, prev2 = 0; int tok_len = 0; bool h1 = false, h2 = false;
        void step(u8 c, int K) {
            if (sscf_rag_sep(c)) {
                if (tok_len > 0) { prev2 = prev1; h2 = h1; prev1 = cur; h1 = true; cur = 0; tok_len = 0; }
            } else { if (tok_len < K) { cur = cur * 257ULL + (u64)c + 1ULL; tok_len++; } }
        }
        bool kp(u64& k) const { if (tok_len == 0) return false; k = cur; return true; }
        bool kb(u64& k) const { if (tok_len == 0 && !h1) return false; k = sscf_rag_mix(prev1 + 0x517cc1b727220a95ULL) ^ (sscf_rag_mix(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2))); return true; }
        bool kt(u64& k) const {
            if (tok_len == 0 && !h1 && !h2) return false;
            u64 a = sscf_rag_mix(prev2 + 0x2545f4914f6cdd1dULL), b = sscf_rag_mix(prev1 + 0x517cc1b727220a95ULL), c0 = sscf_rag_mix(cur + 0x9e3779b97f4a7c15ULL);
            k = sscf_rag_mix(a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (c0 + ((a << 7) ^ (b >> 3)))); return true;
        }
    };
    struct CM {
        unordered_map<u64, int> mp; vector<u32> cnt; vector<int> tot, dist;
        int get(u64 h) { auto it = mp.find(h); if (it != mp.end()) return it->second; int id = (int)mp.size(); mp.emplace(h, id); cnt.resize((size_t)(id + 1) * 256, 0); tot.push_back(0); dist.push_back(0); return id; }
        void add(u64 h, u8 b) { int id = get(h); u32* c = &cnt[(size_t)id * 256]; if (c[b]++ == 0) dist[id]++; tot[id]++; }
        int find(u64 h) const { auto it = mp.find(h); return it == mp.end() ? -1 : it->second; }
    };
    int maxdf = 20000;
    unordered_map<u64, int> vocab; int V = 0;
    for (long long idx = 0; idx < NB; idx++) { /* tokens gathered per row below */ }
    for (int r = 0; r < N; r++) {
        const u8* s = queries + (size_t)r * T; int i = 0;
        while (i < T) {
            if (is_sep_r(s[i])) { i++; continue; }
            int a = i; while (i < T && !is_sep_r(s[i])) i++;
            if (i - a >= 3) { u64 h = thash(s, a, i); if (!vocab.count(h)) { vocab[h] = V++; } }
        }
    }
    vector<int> df(V, 0), keep(V, 0);
    {
        vector<int> loc; loc.reserve(256);
        for (long long d = 0; d < n_docs_total; d++) {
            long long off = d * STRIDE;
            if (off + P > limit) break;
            if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
            const u8* s = &corpus[(size_t)off];
            loc.clear(); int i = 0;
            while (i < P) {
                if (is_sep_r(s[i])) { i++; continue; }
                int a = i; while (i < P && !is_sep_r(s[i])) i++;
                if (i - a >= 3) { u64 h = thash(s, a, i); auto it = vocab.find(h); if (it != vocab.end()) loc.push_back(it->second); }
            }
            sort(loc.begin(), loc.end()); loc.erase(unique(loc.begin(), loc.end()), loc.end());
            for (int id : loc) df[id]++;
        }
    }
    for (int i = 0; i < V; i++) if (df[i] > 0 && df[i] <= maxdf) keep[i] = 1;
    long long Ndocs = 0;
    for (long long d = 0; d < n_docs_total; d++) {
        long long off = d * STRIDE;
        if (off + P > limit) break;
        if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
        Ndocs++;
    }
    struct Post { int doc; u16 tf; };
    vector<vector<Post>> postings(V);
    {
        vector<pair<int, int>> loc; loc.reserve(256);
        for (long long d = 0; d < n_docs_total; d++) {
            long long off = d * STRIDE;
            if (off + P > limit) break;
            if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
            const u8* s = &corpus[(size_t)off];
            loc.clear(); int i = 0;
            while (i < P) {
                if (is_sep_r(s[i])) { i++; continue; }
                int a = i; while (i < P && !is_sep_r(s[i])) i++;
                if (i - a >= 3) { u64 h = thash(s, a, i); auto it = vocab.find(h); if (it != vocab.end() && keep[it->second]) loc.push_back({it->second, 0}); }
            }
            sort(loc.begin(), loc.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t j = 0; j < loc.size();) {
                size_t k = j; while (k < loc.size() && loc[k].first == loc[j].first) k++;
                int tf = (int)(k - j); if (tf > 65535) tf = 65535;
                postings[loc[j].first].push_back({(int)d, (u16)tf}); j = k;
            }
        }
    }
    vector<double> idf(V, 0.0);
    for (int i = 0; i < V; i++) if (!postings[i].empty()) idf[i] = log((double)(Ndocs - postings[i].size() + 0.5) / (postings[i].size() + 0.5) + 1.0);
    array<double, 256> ug; ug.fill(0.5);
    for (long long i = 0; i < limit; i++) {
        if (ex_hi > ex_lo && i >= ex_lo && i < ex_hi) continue;
        ug[corpus[i]] += 1.0;
    }
    double us = 0; for (double x : ug) us += x;
    vector<float> unigram(256); for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / us);
    const int ORDS[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    const int NORD = 10;
    vector<float> scores(Ndocs, 0.0f); vector<int> touched;
    vector<u8> locbuf; locbuf.reserve(topk * P);
    int grp = max(1, group_rows);
    for (int gr = 0; gr < N; gr += grp) {
        int g = min(grp, N - gr);
        int Lstream = g * T;
        const u8* qstr = queries + (size_t)gr * T;
        WSt qstate;
        for (int cs = 0; cs < Lstream; cs += chunk_bytes) {
            int ce = min(Lstream, cs + chunk_bytes);
            vector<int> qterms;
            int qs = max(0, cs - win_bytes);
            {
                unordered_map<int, int> tfm; int i = qs;
                while (i < cs) {
                    if (is_sep_r(qstr[i])) { i++; continue; }
                    int a = i; while (i < cs && !is_sep_r(qstr[i])) i++;
                    if (i - a >= 3) {
                        u64 h = thash(qstr, a, i); auto it = vocab.find(h);
                        if (it != vocab.end() && !postings[it->second].empty()) { int id = it->second; auto jt = tfm.find(id); if (jt == tfm.end()) tfm[id] = 1; else jt->second++; }
                    }
                }
                for (auto& kv : tfm) qterms.push_back(kv.first);
            }
            touched.clear();
            for (int id : qterms) {
                double w = idf[id];
                for (const auto& po : postings[id]) {
                    int d = po.doc; double tf = po.tf; double sc = w * (tf * 2.2) / (tf + 1.2);
                    if (scores[d] == 0.0f) touched.push_back(d);
                    scores[d] += (float)sc;
                }
            }
            vector<pair<float, int>> cand; cand.reserve(touched.size());
            for (int d : touched) cand.push_back({scores[d], d});
            for (int d : touched) scores[d] = 0.0f;
            int K = topk;
            if ((int)cand.size() > K) { nth_element(cand.begin(), cand.begin() + K, cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; }); cand.resize(K); }
            sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            locbuf.clear();
            for (auto& pr : cand) { long long off = (long long)pr.second * STRIDE; locbuf.insert(locbuf.end(), corpus.begin() + off, corpus.begin() + off + P); }
            CM wpre, wbig, wtri, cctx[NORD];
            {
                WSt st; int i = 0; int n = (int)locbuf.size();
                while (i < n) {
                    u64 k;
                    if (st.kp(k)) wpre.add(k, locbuf[i]);
                    if (st.kb(k)) wbig.add(k, locbuf[i]);
                    if (st.kt(k)) wtri.add(k, locbuf[i]);
                    for (int oi = 0; oi < NORD; oi++) { int Lc = ORDS[oi]; if (i >= Lc) { u64 h = 0; for (int j = i - Lc; j < i; j++) h = h * 257ULL + (u64)locbuf[j]; cctx[oi].add(h, locbuf[i]); } }
                    st.step(locbuf[i], 16); i++;
                }
            }
            for (int t = cs; t < ce; t++) {
                vector<float> p0 = unigram, p1 = unigram, p2 = unigram;
                int cov = 0, bestord = 0;
                for (int oi = 0; oi < NORD; oi++) {
                    int Lc = ORDS[oi]; if (t < Lc) continue;
                    u64 h = 0; for (int j = t - Lc; j < t; j++) h = h * 257ULL + (u64)qstr[j];
                    int id = cctx[oi].find(h); if (id < 0) continue;
                    int tot = cctx[oi].tot[id]; if (tot <= 0) continue;
                    int dist = cctx[oi].dist[id]; double al = 32.0 * (double)dist; double inv = 1.0 / ((double)tot + al);
                    const u32* cnt = &cctx[oi].cnt[(size_t)id * 256];
                    for (int v = 0; v < 256; v++) p1[v] = (float)(((double)cnt[v] + al * (double)p1[v]) * inv);
                    cov += tot; if (Lc > bestord) bestord = Lc;
                }
                double alw = fabs((double)neg_word);
                auto apply_word = [&](const CM& cm, u64 key, bool ok, vector<float>& dst) -> int {
                    if (!ok) return 0;
                    int id = cm.find(key); if (id < 0) return 0;
                    int tot = cm.tot[id]; if (tot <= 0) return 0;
                    double al = alw * (double)cm.dist[id]; double inv = 1.0 / ((double)tot + al);
                    const u32* cnt = &cm.cnt[(size_t)id * 256];
                    for (int v = 0; v < 256; v++) dst[v] = (float)(((double)cnt[v] + al * (double)dst[v]) * inv);
                    return tot;
                };
                u64 kp_key = 0, kb_key = 0, kt_key = 0;
                bool okp = qstate.kp(kp_key), okb = qstate.kb(kb_key), okt = qstate.kt(kt_key);
                int tpre = apply_word(wpre, kp_key, okp, p0);
                int tbig = apply_word(wbig, kb_key, okb, p0);
                int ttri = apply_word(wtri, kt_key, okt, p0);
                cov += tpre + tbig + ttri;
                if (okp && tpre > 0 && qstate.tok_len > bestord) bestord = qstate.tok_len;
                // combined p2: char then word
                {
                    for (int oi = 0; oi < NORD; oi++) {
                        int Lc = ORDS[oi]; if (t < Lc) continue;
                        u64 h = 0; for (int j = t - Lc; j < t; j++) h = h * 257ULL + (u64)qstr[j];
                        int id = cctx[oi].find(h); if (id < 0) continue;
                        int tot = cctx[oi].tot[id]; if (tot <= 0) continue;
                        int dist = cctx[oi].dist[id]; double al = 32.0 * (double)dist; double inv = 1.0 / ((double)tot + al);
                        const u32* cnt = &cctx[oi].cnt[(size_t)id * 256];
                        for (int v = 0; v < 256; v++) p2[v] = (float)(((double)cnt[v] + al * (double)p2[v]) * inv);
                    }
                    apply_word(wpre, kp_key, okp, p2);
                    apply_word(wbig, kb_key, okb, p2);
                    apply_word(wtri, kt_key, okt, p2);
                }
                int y = qstr[t];
                vector<float>* ps[3] = {&p0, &p1, &p2};
                for (int ch = 0; ch < 3; ch++) {
                    double cs257[257]; cs257[0] = 0.0;
                    for (int v = 0; v < 256; v++) cs257[v + 1] = cs257[v] + (double)(*ps[ch])[v];
                    int pfx = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        int width = 1 << (8 - bit), lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
                        double m0 = cs257[mid] - cs257[lo], m1 = cs257[hi] - cs257[mid];
                        double p1v = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                        if (p1v < 1e-7) p1v = 1e-7; if (p1v > 1.0 - 1e-7) p1v = 1.0 - 1e-7;
                        double full = log(p1v / (1.0 - p1v)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                        out_bits[(((size_t)ch * NB + (size_t)gr * T + t) * 8) + bit] = (float)full;
                        pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                    }
                }
                out_meta[(size_t)gr * T + t] = (bestord << 24) | min(cov, 0xffffff);
                qstate.step(qstr[t], 16);
            }
        }
    }
    return 0;
}

static int sscf_corpus_adaptive_scan(
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_alphas, const double* alphas,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 0 || n_orders <= 0) return 1;
    long long NB = (long long)N * T;
    for (long long i = 0; i < NB * 8; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    int maxT = T + 2;
    vector<uint64_t> pow257(maxT + 1); pow257[0] = 1;
    for (int i = 1; i <= maxT; i++) pow257[i] = pow257[i-1] * 257ULL;
    vector<double> p((size_t)n_alphas * 256);
    vector<double> cum(257);
    for (int b = 0; b < N; b++) {
        const uint8_t* s = queries + (size_t)b * T;
        vector<vector<int>> qid(n_orders, vector<int>(T, -1));
        vector<int> nk(n_orders, 0);
        for (int oi = 0; oi < n_orders; oi++) {
            int L = orders[oi];
            if (L <= 0 || L >= T) continue;
            unordered_map<uint64_t, int> mp; mp.reserve((size_t)T * 2 + 10);
            auto get_id = [&](uint64_t h) -> int {
                auto it = mp.find(h);
                if (it != mp.end()) return it->second;
                int id = (int)mp.size(); mp.emplace(h, id); return id;
            };
            uint64_t h = 0;
            for (int i = 0; i < L; i++) h = h * 257ULL + (uint64_t)s[i] + 1ULL;
            for (int i = L; i < T; i++) {
                qid[oi][i] = get_id(h);
                if (i + 1 < T) {
                    h = (h - ((uint64_t)s[i - L] + 1ULL) * pow257[L - 1]) * 257ULL + (uint64_t)s[i] + 1ULL;
                }
            }
            nk[oi] = (int)mp.size();
        }
        vector<vector<uint32_t>> counts(n_orders), tots(n_orders);
        vector<vector<uint16_t>> dists(n_orders);
        for (int oi = 0; oi < n_orders; oi++) {
            counts[oi].assign((size_t)nk[oi] * 256, 0);
            tots[oi].assign((size_t)nk[oi], 0);
            dists[oi].assign((size_t)nk[oi], 0);
        }
        for (int i = 0; i < T; i++) {
            for (int c = 0; c < n_alphas; c++)
                for (int v = 0; v < 256; v++) p[(size_t)c * 256 + v] = 1.0 / 256.0;
            int maxL = 0; uint32_t maxcov = 0;
            for (int oi = 0; oi < n_orders; oi++) {
                int id = qid[oi][i]; if (id < 0) continue;
                uint32_t* cnt = &counts[oi][(size_t)id * 256];
                uint32_t tot = tots[oi][id];
                if (tot == 0) continue;
                int dist = (int)dists[oi][id];
                int L = orders[oi]; if (L > maxL) maxL = L; if (tot > maxcov) maxcov = tot;
                for (int c = 0; c < n_alphas; c++) {
                    double alpha = alphas[c];
                    if (alpha < 0.0) alpha = (-alpha) * (double)dist;
                    double inv = 1.0 / ((double)tot + alpha);
                    double* pp = &p[(size_t)c * 256];
                    for (int v = 0; v < 256; v++) pp[v] = ((double)cnt[v] + alpha * pp[v]) * inv;
                }
            }
            int y = s[i];
            for (int c = 0; c < n_alphas; c++) {
                const double* pp = &p[(size_t)c * 256];
                cum[0] = 0.0;
                for (int v = 0; v < 256; v++) cum[v + 1] = cum[v] + pp[v];
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                    double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[((size_t)c * NB + (size_t)b * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = maxcov > 0xffffffu ? 0xffffffu : maxcov;
            out_meta[(size_t)b * T + i] = (int32_t)((maxL << 24) | (int)cval);
            for (int oi = 0; oi < n_orders; oi++) {
                int id = qid[oi][i]; if (id < 0) continue;
                uint32_t& cv = counts[oi][(size_t)id * 256 + s[i]];
                if (cv == 0) dists[oi][id]++;
                cv++;
                tots[oi][id]++;
            }
        }
    }
    return 0;
}
} // namespace v74retr_corpus

// ---- embedded retrieval kernel: v74retr_online ----
namespace v74retr_online {

using namespace std;
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u8 lower_ascii(u8 c) { return (c >= 'A' && c <= 'Z') ? (u8)(c + 32) : c; }

struct SmallCounts {
    vector<pair<u8, u32>> v;
    void add(u8 c) {
        for (auto &p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) v.push_back({c, 1});
    }
};

static inline void byte_expert_logits(const SmallCounts& sc, u8 y, double beta,
                                      float* out8) {
    // Conditional bit logits from sparse byte counts + symmetric beta prior.
    // y supplies only prefix bits < b, so each output bit is causal.
    for (int b = 0; b < 8; b++) {
        int width = 1 << (8 - b);
        int pfx = (b == 0) ? 0 : ((int)y >> (8 - b));
        int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
        double m0 = 0.0, m1 = 0.0;
        for (const auto& p : sc.v) {
            int v = (int)p.first;
            if (v >= lo && v < hi) {
                if (v < mid) m0 += (double)p.second; else m1 += (double)p.second;
            }
        }
        double tot = m0 + m1;
        double logit = 0.0;
        if (tot > 0.0) {
            double p1 = (m1 + beta) / (tot + 2.0 * beta);
            if (p1 < 1e-6) p1 = 1e-6; if (p1 > 1.0 - 1e-6) p1 = 1.0 - 1e-6;
            logit = log(p1 / (1.0 - p1));
            if (logit < -6.0) logit = -6.0; if (logit > 6.0) logit = 6.0;
        }
        out8[b] = (float)logit;
    }
}

static inline int byte_class(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}

static const int N_BYTE_EXP = 8;
static const int N_BIT_EXP = 4;
static const int N_LOCAL_EXPERTS = 14; // 8 byte + 4 bit + 1 match + 1 bias
static const int BYTE_OFF[8][4] = {
    {1, 2, 3, 5}, {1, 3, 5, 7}, {2, 3, 4, 0}, {1, 4, 8, 0},
    {1, 2, 4, 8}, {1, 2, 3, 0}, {1, 0, 0, 0}, {1, 2, 0, 0}
};
static const int BYTE_LEN[8] = {4, 4, 3, 3, 4, 3, 1, 2};
static const int BYTE_LOWER[8] = {0, 0, 0, 0, 0, 1, 0, 0};
static const double BYTE_BETA[8] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
static const int BIT_ORDERS[4] = {0, 1, 2, 3};
static const int MATCH_CANDS = 8;

static inline u64 bit_ctx_key(int om, int ord, int b, int pfx,
                              const u8* s, int t) {
    u64 h = (u64)((b << 8) | pfx);
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)(om + 1) << 56));
}

static inline float bit_ctx_logit(
    const unordered_map<u64, pair<u32, u32>>& bm, int om, int ord,
    int b, int pfx, const u8* s, int t) {
    if (t < ord) return 0.0f;
    u64 h = bit_ctx_key(om, ord, b, pfx, s, t);
    auto it = bm.find(h);
    if (it == bm.end()) return 0.0f;
    double n0 = (double)it->second.first, n1 = (double)it->second.second;
    double p1 = (n1 + 0.5) / (n0 + n1 + 1.0);
    double lg = log(p1 / (1.0 - p1));
    if (lg < -5.0) lg = -5.0; if (lg > 5.0) lg = 5.0;
    return (float)lg;
}

struct MatchCands { int p[MATCH_CANDS]; int n = 0; };

static int sscf_online_mixer_scan(
    int N, int T, const unsigned char* queries,
    int n_base, const float* base_logits, const int* base_mask,
    int n_modes, const int* mode_buckets, const int* mode_bucket_kind,
    const double* mode_lr, const float* init_w,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 1 || n_modes <= 0) return 1;
    const int n_experts = n_base + N_LOCAL_EXPERTS;
    const int old_byte_base = n_base;
    const int old_bit_base = n_base + 6;
    const int match_expert_idx = n_base + 10;
    const int bias_expert_idx = n_base + 11;
    const int new_byte_base = n_base + 12;
    const double eps = 1e-5;

    for (int row = 0; row < N; row++) {
        const u8* s = queries + (size_t)row * T;
        const float* brow = base_logits ? (base_logits + (size_t)row * T * n_base * 8) : nullptr;
        // Per-mode weight and AdaGrad accumulators:
        // [8 bits][bucket][n_experts]
        vector<vector<double>> W(n_modes), G2(n_modes);
        vector<int> WB(n_modes);
        for (int mi = 0; mi < n_modes; mi++) {
            if (mode_bucket_kind[mi] >= 100) { WB[mi] = 0; continue; }
            int B = max(1, min(32, mode_buckets[mi]));
            WB[mi] = B;
            size_t sz = (size_t)8 * B * n_experts;
            W[mi].assign(sz, 0.0);
            G2[mi].assign(sz, 1e-6);
            if (init_w) {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int e = 0; e < n_experts; e++)
                            W[mi][((size_t)b * B + bk) * n_experts + e] =
                                (double)init_w[(size_t)b * n_experts + e];
            }
        }
        // Online local models
        vector<unordered_map<u64, SmallCounts>> byte_maps(N_BYTE_EXP);
        for (int m = 0; m < N_BYTE_EXP; m++) byte_maps[m].reserve(2048);
        vector<unordered_map<u64, pair<u32, u32>>> bit_maps(N_BIT_EXP);
        for (int m = 0; m < N_BIT_EXP; m++) bit_maps[m].reserve(4096);
        unordered_map<u64, MatchCands> match_map;
        match_map.reserve(2048);
        vector<float> x(n_experts);
        vector<float> byte_logit((size_t)N_BYTE_EXP * 8);
        int match_len_cur = 0;

        for (int t = 0; t < T; t++) {
            u8 y = s[t];
            // Compute local byte-context keys for this position (history only).
            u64 bkeys[N_BYTE_EXP];
            bool bvalid[N_BYTE_EXP];
            for (int m = 0; m < N_BYTE_EXP; m++) {
                int maxoff = 0;
                for (int j = 0; j < BYTE_LEN[m]; j++)
                    maxoff = max(maxoff, BYTE_OFF[m][j]);
                bvalid[m] = (t >= maxoff);
                u64 h = 0;
                if (bvalid[m]) {
                    for (int j = 0; j < BYTE_LEN[m]; j++) {
                        u8 c = s[t - BYTE_OFF[m][j]];
                        if (BYTE_LOWER[m]) c = lower_ascii(c);
                        h = h * 1000003ULL + (u64)c + 17ULL;
                    }
                    h = mix64(h ^ (u64)(m + 1) * 0x9e3779b97f4a7c15ULL);
                } else h = 0;
                bkeys[m] = h;
                if (bvalid[m]) {
                    auto it = byte_maps[m].find(h);
                    if (it != byte_maps[m].end())
                        byte_expert_logits(it->second, y, BYTE_BETA[m], &byte_logit[(size_t)m * 8]);
                    else
                        for (int b = 0; b < 8; b++) byte_logit[(size_t)m * 8 + b] = 0.0f;
                } else
                    for (int b = 0; b < 8; b++) byte_logit[(size_t)m * 8 + b] = 0.0f;
            }
            // Match model state from history only (pick longest of recent candidates).
            int match_pred = -1;
            match_len_cur = 0;
            if (t >= 4) {
                u64 h = 0;
                for (int j = 4; j >= 1; j--) h = h * 1315423911ULL + (u64)s[t - j] + 1ULL;
                auto it = match_map.find(h);
                if (it != match_map.end()) {
                    int best_p = -1, best_len = 0;
                    for (int ci = 0; ci < it->second.n; ci++) {
                        int p = it->second.p[ci];
                        if (p <= 0 || p >= t) continue;
                        int len = 4;
                        while (len < 128 && t - 1 - len >= 0 && p - 1 - len >= 0 &&
                               s[t - 1 - len] == s[p - 1 - len]) len++;
                        if (len > best_len) { best_len = len; best_p = p; }
                    }
                    if (best_p >= 0 && best_p < T) {
                        match_len_cur = best_len;
                        match_pred = (int)s[best_p];
                    }
                }
                MatchCands &mc = match_map[h];
                if (mc.n < MATCH_CANDS) mc.p[mc.n++] = t;
                else {
                    for (int ci = 1; ci < MATCH_CANDS; ci++) mc.p[ci - 1] = mc.p[ci];
                    mc.p[MATCH_CANDS - 1] = t;
                }
            }
            int pfx = 0;
            for (int b = 0; b < 8; b++) {
                int ybit = (y >> (7 - b)) & 1;
                // base experts
                int e = 0;
                for (int c = 0; c < n_base; c++, e++) {
                    float v = 0.0f;
                    if (brow && (!base_mask || base_mask[c])) {
                        v = brow[((size_t)t * n_base + c) * 8 + b];
                        if (!isfinite(v)) v = 0.0f;
                        if (v < -30.0f) v = -30.0f; if (v > 30.0f) v = 30.0f;
                    }
                    x[e] = v;
                }
                // original 6 local byte-context experts
                for (int m = 0; m < 6; m++) x[e++] = byte_logit[(size_t)m * 8 + b];
                // local bit-context experts (orders 0..3)
                for (int om = 0; om < N_BIT_EXP; om++, e++)
                    x[e] = bit_ctx_logit(bit_maps[om], om, BIT_ORDERS[om],
                                         b, pfx, s, t);
                // match expert
                if (match_pred >= 0) {
                    int pred = match_pred;
                    bool pref_ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { pref_ok = false; break; }
                    }
                    if (pref_ok) {
                        double strength = min(6.0, 1.25 + 0.45 * (double)match_len_cur);
                        int pbit = (pred >> (7 - b)) & 1;
                        x[e++] = (float)(pbit ? strength : -strength);
                    } else x[e++] = 0.0f;
                } else x[e++] = 0.0f;
                // bias (kept at its historical index)
                x[e++] = 1.0f;
                // additional contiguous byte-context experts: order 1, order 2
                for (int m = 6; m < N_BYTE_EXP; m++)
                    x[e++] = byte_logit[(size_t)m * 8 + b];
                // prediction and causal update for every mode
                for (int mi = 0; mi < n_modes; mi++) {
                    int kind = mode_bucket_kind[mi];
                    if (kind >= 100) {
                        int ee = kind - 100;
                        if (ee < 0) ee = 0; if (ee >= n_experts) ee = n_experts - 1;
                        out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = x[ee];
                        continue;
                    }
                    int B = WB[mi];
                    int bk = 0;
                    if (kind == 1) {
                        int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                        bk = cls % B;
                    } else if (kind == 2) {
                        int cls = 0;
                        if (match_len_cur >= 4) cls = (match_len_cur < 7) ? 1 : ((match_len_cur < 13) ? 2 : 3);
                        bk = cls % B;
                    } else if (kind == 3) {
                        bk = ((t > 0) ? (byte_class(s[t - 1]) & 1) : 0) % B;
                    } else if (kind == 4) {
                        bk = ((t > 0) ? ((int)s[t - 1] & (B - 1)) : 0) % B;
                    } else if (kind == 5) {
                        int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 5) % B;
                    } else if (kind == 6) {
                        bk = ((t > 0) ? (((int)s[t - 1] >> 4) & 15) : 0) % B;
                    } else if (kind == 7) {
                        int cls = (t > 0) ? (byte_class(s[t - 1]) & 1) : 0;
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 2) % B;
                    } else if (kind == 8) {
                        bk = pfx % B;
                    }
                    size_t base_idx = ((size_t)b * B + bk) * n_experts;
                    double* w = &W[mi][base_idx];
                    double* g2 = &G2[mi][base_idx];
                    double z = 0.0;
                    for (int ee = 0; ee < n_experts; ee++) z += w[ee] * (double)x[ee];
                    if (z > 15.0) z = 15.0; if (z < -15.0) z = -15.0;
                    out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = (float)z;
                    double p = 1.0 / (1.0 + exp(-z));
                    double err = (double)ybit - p;
                    double lr = mode_lr[mi];
                    for (int ee = 0; ee < n_experts; ee++) {
                        double xe = (double)x[ee];
                        g2[ee] += xe * xe;
                        double upd = lr * err * xe / sqrt(g2[ee] + eps);
                        double nw = w[ee] + upd;
                        if (nw > 12.0) nw = 12.0; if (nw < -12.0) nw = -12.0;
                        w[ee] = nw;
                    }
                }
                // Update bit-level context maps after predicting this bit.
                for (int om = 0; om < N_BIT_EXP; om++) {
                    int ord = BIT_ORDERS[om];
                    if (t < ord) continue;
                    u64 h = bit_ctx_key(om, ord, b, pfx, s, t);
                    auto &ab = bit_maps[om][h];
                    if (ybit) { if (ab.second < 1000000000u) ab.second++; }
                    else { if (ab.first < 1000000000u) ab.first++; }
                }
                pfx = (pfx << 1) | ybit;
            }
            // Update local byte context counts after observing full byte.
            for (int m = 0; m < N_BYTE_EXP; m++)
                if (bvalid[m]) byte_maps[m][bkeys[m]].add(y);
            if (out_meta) out_meta[(size_t)row * T + t] = match_len_cur;
        }
    }
    return 0;
}
} // namespace v74retr_online

// ---- embedded retrieval kernel: v74retr_rich ----
namespace v74retr_rich {

using namespace std;
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u8 lower_ascii(u8 c) { return (c >= 'A' && c <= 'Z') ? (u8)(c + 32) : c; }
static inline int byte_class(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}
struct SmallCounts {
    vector<pair<u8, u32>> v;
    void add(u8 c) {
        for (auto &p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) v.push_back({c, 1});
    }
};
static inline void byte_expert_logits(const SmallCounts& sc, u8 y, double beta,
                                      float* out8) {
    for (int b = 0; b < 8; b++) {
        int width = 1 << (8 - b);
        int pfx = (b == 0) ? 0 : ((int)y >> (8 - b));
        int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
        double m0 = 0.0, m1 = 0.0;
        for (const auto& p : sc.v) {
            int v = (int)p.first;
            if (v >= lo && v < hi) {
                if (v < mid) m0 += (double)p.second; else m1 += (double)p.second;
            }
        }
        double tot = m0 + m1;
        double logit = 0.0;
        if (tot > 0.0) {
            double p1 = (m1 + beta) / (tot + 2.0 * beta);
            if (p1 < 1e-6) p1 = 1e-6; if (p1 > 1.0 - 1e-6) p1 = 1.0 - 1e-6;
            logit = log(p1 / (1.0 - p1));
            if (logit < -6.0) logit = -6.0; if (logit > 6.0) logit = 6.0;
        }
        out8[b] = (float)logit;
    }
}

static const int N_BYTE_R = 16;
static const int BR_OFF[16][12] = {
    {1,0,0,0,0,0,0,0,0,0,0,0},
    {1,2,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,0,0,0,0,0,0,0,0,0},
    {1,3,5,0,0,0,0,0,0,0,0,0},
    {1,2,4,8,0,0,0,0,0,0,0,0},
    {1,2,3,4,0,0,0,0,0,0,0,0},
    {1,0,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,0,0,0,0},
    {1,2,4,6,8,12,0,0,0,0,0,0},
    {2,3,4,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,10,12,0,0},
    {1,2,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,9,10,11,12}
};
static const int BR_LEN[16] = {1,2,3,3,4,4,1,6,8,6,3,5,10,2,3,12};
static const int BR_LOWER[16] = {1,1,1,1,1,1,0,1,1,1,1,1,1,0,0,1};
static const double BR_BETA[16] = {
    0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5
};
static const int BR_MAXOFF[16] = {1,2,3,5,8,4,1,6,8,12,4,5,12,2,3,12};

static const int N_BIT_R = 9;
static const int BIT_ORD_R[9] = {0,1,2,3,4,5,6,8,12};
static inline u64 rich_bit_key(int om, int ord, int b, int pfx,
                               const u8* s, int t) {
    u64 h = (u64)(((b & 7) << 8) | (pfx & 255));
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)(om + 1) << 56));
}
static inline float rich_bit_logit(
    const unordered_map<u64, pair<u32, u32>>& bm, int om, int ord,
    int b, int pfx, const u8* s, int t) {
    if (t < ord) return 0.0f;
    u64 h = rich_bit_key(om, ord, b, pfx, s, t);
    auto it = bm.find(h);
    if (it == bm.end()) return 0.0f;
    double n0 = (double)it->second.first, n1 = (double)it->second.second;
    double p1 = (n1 + 0.5) / (n0 + n1 + 1.0);
    double lg = log(p1 / (1.0 - p1));
    if (lg < -5.0) lg = -5.0; if (lg > 5.0) lg = 5.0;
    return (float)lg;
}
static inline u64 rich_byte_key(int m, const u8* s, int t) {
    u64 h = (u64)(m + 1) * 0x9e3779b97f4a7c15ULL + 17ULL;
    int len = BR_LEN[m];
    for (int j = 0; j < len; j++) {
        u8 c = s[t - BR_OFF[m][j]];
        if (BR_LOWER[m]) c = lower_ascii(c);
        h = h * 1000003ULL + (u64)c + 17ULL + (u64)j * 131ULL;
    }
    return mix64(h ^ ((u64)(m + 1) << 52));
}
static inline u64 rich_ppm_key(int ord, const u8* s, int t) {
    u64 h = 1000003ULL + (u64)ord * 9176ULL;
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)ord << 56));
}
struct MatchList { int p[16]; int n = 0; };
static inline void add_match(MatchList &ml, int pos, int cap) {
    if (ml.n < cap) ml.p[ml.n++] = pos;
    else {
        for (int i = 1; i < ml.n; i++) ml.p[i - 1] = ml.p[i];
        ml.p[ml.n - 1] = pos;
    }
}
struct MatchCand { int pred; int len; double w; };

static int sscf_rich_retrieval_scan(
    int N, int T, const unsigned char* queries,
    int R_base, const float* base_logits, const int* base_mask,
    int n_modes, const int* mode_buckets, const int* mode_kind,
    const double* mode_lr, const float* init_w,
    float* out_bits) {
    if (N <= 0 || T <= 1 || R_base <= 0 || n_modes <= 0) return 1;
    const int E_BYTE = R_base;
    const int E_BIT = E_BYTE + N_BYTE_R;
    const int E_PPM = E_BIT + N_BIT_R;
    const int E_MATCH = E_PPM + 1;
    const int E_MATCH_PROB = E_PPM + 2;
    const int E_BIAS = E_PPM + 3;
    const int n_experts = E_PPM + 4;
    const double eps = 1e-5;
    int active_base = 0;
    for (int c = 0; c < R_base; c++) if (!base_mask || base_mask[c]) active_base++;
    if (active_base <= 0) active_base = 1;

    for (int row = 0; row < N; row++) {
        const u8* s = queries + (size_t)row * T;
        const float* brow = base_logits
            ? base_logits + (size_t)row * T * R_base * 8 : nullptr;
        vector<unordered_map<u64, SmallCounts>> byte_maps(N_BYTE_R);
        for (int m = 0; m < N_BYTE_R; m++) byte_maps[m].reserve(768);
        vector<unordered_map<u64, SmallCounts>> ppm_maps(9);
        for (int o = 1; o <= 8; o++) ppm_maps[o].reserve(1024);
        vector<unordered_map<u64, pair<u32, u32>>> bit_maps(N_BIT_R);
        for (int m = 0; m < N_BIT_R; m++) bit_maps[m].reserve(2048);
        unordered_map<u64, MatchList> match4_map, match8_map;
        match4_map.reserve(1024); match8_map.reserve(1024);

        vector<int> WB(n_modes, 0);
        vector<vector<double>> W(n_modes), G2(n_modes);
        for (int mi = 0; mi < n_modes; mi++) {
            if (mode_kind[mi] >= 100) continue;
            int B = max(1, min(32, mode_buckets[mi]));
            WB[mi] = B;
            size_t sz = (size_t)8 * B * n_experts;
            W[mi].assign(sz, 0.0);
            G2[mi].assign(sz, 1e-6);
            float *iw = init_w ? nullptr : nullptr;
            if (init_w) {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int e = 0; e < n_experts; e++)
                            W[mi][((size_t)b * B + bk) * n_experts + e] =
                                (double)init_w[(size_t)b * n_experts + e];
            } else {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int c = 0; c < R_base; c++)
                            if (!base_mask || base_mask[c])
                                W[mi][((size_t)b * B + bk) * n_experts + c] =
                                    1.0 / (double)active_base;
            }
        }
        vector<float> x(n_experts);
        vector<float> byte_logit((size_t)N_BYTE_R * 8);
        int match_len_cur = 0;

        for (int t = 0; t < T; t++) {
            u8 y = s[t];
            // Build history byte context keys for this position.
            u64 bkeys[N_BYTE_R];
            bool bvalid[N_BYTE_R];
            for (int m = 0; m < N_BYTE_R; m++) {
                bvalid[m] = (t >= BR_MAXOFF[m]);
                bkeys[m] = bvalid[m] ? rich_byte_key(m, s, t) : 0ULL;
                if (bvalid[m]) {
                    auto it = byte_maps[m].find(bkeys[m]);
                    if (it != byte_maps[m].end())
                        byte_expert_logits(it->second, y, BR_BETA[m],
                                           &byte_logit[(size_t)m * 8]);
                    else
                        for (int b = 0; b < 8; b++)
                            byte_logit[(size_t)m * 8 + b] = 0.0f;
                } else
                    for (int b = 0; b < 8; b++)
                        byte_logit[(size_t)m * 8 + b] = 0.0f;
            }
            // PPM history map pointers (orders 1..8).
            const SmallCounts* ppm_ptr[9] = {nullptr};
            for (int o = 1; o <= 8; o++) {
                if (t < o) continue;
                u64 k = rich_ppm_key(o, s, t);
                auto it = ppm_maps[o].find(k);
                if (it != ppm_maps[o].end()) ppm_ptr[o] = &it->second;
            }
            // Match candidates from hash-4 and hash-8 history maps.
            MatchCand cands[32];
            int nc = 0;
            int best_len = 0, best_pred = -1;
            double best_w = 0.0;
            auto collect_match = [&](unordered_map<u64, MatchList>& mp,
                                     u64 key, int base_len, int max_len) {
                auto it = mp.find(key);
                if (it == mp.end()) return;
                for (int ci = 0; ci < it->second.n; ci++) {
                    int p = it->second.p[ci];
                    if (p <= 0 || p >= t) continue;
                    int len = base_len;
                    while (len < max_len && t - 1 - len >= 0 &&
                           p - 1 - len >= 0 &&
                           s[t - 1 - len] == s[p - 1 - len]) len++;
                    if (len < base_len) continue;
                    int pred = (int)s[p];
                    double w = exp(0.16 * (double)min(len, 80));
                    bool dup = false;
                    for (int q = 0; q < nc; q++)
                        if (cands[q].pred == pred) { dup = true;
                            if (w > cands[q].w) cands[q].w = w;
                            if (len > cands[q].len) cands[q].len = len;
                            break; }
                    if (!dup && nc < 32) cands[nc++] = {pred, len, w};
                    if (len > best_len || (len == best_len && w > best_w)) {
                        best_len = len; best_pred = pred; best_w = w;
                    }
                }
            };
            u64 h4 = 0ULL, h8 = 0ULL;
            if (t >= 4) {
                for (int j = 4; j >= 1; j--)
                    h4 = h4 * 1315423911ULL + (u64)s[t - j] + 1ULL;
                h4 = mix64(h4 ^ 0x9e3779b97f4a7c15ULL);
                collect_match(match4_map, h4, 4, 256);
            }
            if (t >= 8) {
                for (int j = 8; j >= 1; j--)
                    h8 = h8 * 1315423911ULL + (u64)s[t - j] + 1ULL;
                h8 = mix64(h8 ^ 0xd6e8feb86659fd93ULL);
                collect_match(match8_map, h8, 8, 256);
            }
            match_len_cur = best_len;
            int pfx = 0;
            for (int b = 0; b < 8; b++) {
                int ybit = (y >> (7 - b)) & 1;
                int e = 0;
                for (int c = 0; c < R_base; c++, e++) {
                    float v = 0.0f;
                    if (brow && (!base_mask || base_mask[c])) {
                        v = brow[((size_t)t * R_base + c) * 8 + b];
                        if (!isfinite(v)) v = 0.0f;
                        if (v < -30.0f) v = -30.0f;
                        if (v > 30.0f) v = 30.0f;
                    }
                    x[e] = v;
                }
                for (int m = 0; m < N_BYTE_R; m++, e++)
                    x[e] = byte_logit[(size_t)m * 8 + b];
                for (int om = 0; om < N_BIT_R; om++, e++)
                    x[e] = rich_bit_logit(bit_maps[om], om, BIT_ORD_R[om],
                                          b, pfx, s, t);
                // Hierarchical PPM-bit interpolated expert.
                double ppm_p = 0.5;
                int width = 1 << (8 - b);
                int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
                for (int o = 1; o <= 8; o++) {
                    if (!ppm_ptr[o]) continue;
                    double m0 = 0.0, m1 = 0.0;
                    for (const auto& pr : ppm_ptr[o]->v) {
                        int v = (int)pr.first;
                        if (v >= lo && v < hi) {
                            if (v < mid) m0 += (double)pr.second;
                            else m1 += (double)pr.second;
                        }
                    }
                    double alpha = 1.5;
                    ppm_p = (m1 + alpha * ppm_p) / (m0 + m1 + alpha);
                }
                if (ppm_p < 1e-5) ppm_p = 1e-5;
                if (ppm_p > 1.0 - 1e-5) ppm_p = 1.0 - 1e-5;
                double ppm_lg = log(ppm_p / (1.0 - ppm_p));
                if (ppm_lg < -6.0) ppm_lg = -6.0;
                if (ppm_lg > 6.0) ppm_lg = 6.0;
                x[e++] = (float)ppm_lg;
                // Single best match expert.
                float ms = 0.0f;
                if (best_pred >= 0) {
                    bool ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (best_pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { ok = false; break; }
                    }
                    if (ok) {
                        double strength = min(8.0, 1.0 + 0.42 * (double)best_len);
                        int pbit = (best_pred >> (7 - b)) & 1;
                        ms = (float)(pbit ? strength : -strength);
                    }
                }
                x[e++] = ms;
                // Multi-candidate weighted match expert.
                double mw0 = 0.0, mw1 = 0.0;
                for (int q = 0; q < nc; q++) {
                    bool ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (cands[q].pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { ok = false; break; }
                    }
                    if (!ok) continue;
                    int pbit = (cands[q].pred >> (7 - b)) & 1;
                    if (pbit) mw1 += cands[q].w; else mw0 += cands[q].w;
                }
                double mp_lg = 0.0;
                if (mw0 + mw1 > 0.0) {
                    double p1 = (mw1 + 0.5) / (mw0 + mw1 + 1.0);
                    if (p1 < 1e-5) p1 = 1e-5;
                    if (p1 > 1.0 - 1e-5) p1 = 1.0 - 1e-5;
                    mp_lg = log(p1 / (1.0 - p1));
                    if (mp_lg < -6.0) mp_lg = -6.0;
                    if (mp_lg > 6.0) mp_lg = 6.0;
                }
                x[e++] = (float)mp_lg;
                x[e++] = 1.0f;
                // Every mode predicts from x, then updates causally.
                for (int mi = 0; mi < n_modes; mi++) {
                    int kind = mode_kind[mi];
                    if (kind >= 100) {
                        int ee = kind - 100;
                        if (ee < 0) ee = 0;
                        if (ee >= n_experts) ee = n_experts - 1;
                        out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = x[ee];
                        continue;
                    }
                    int B = WB[mi];
                    int bk = 0;
                    int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                    if (kind == 1) {
                        bk = cls % B;
                    } else if (kind == 2) {
                        int mc = 0;
                        if (match_len_cur >= 4)
                            mc = (match_len_cur < 7) ? 1 :
                                 ((match_len_cur < 13) ? 2 : 3);
                        bk = mc % B;
                    } else if (kind == 5) {
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 5) % B;
                    } else if (kind == 8) {
                        bk = pfx % B;
                    } else if (kind == 9) {
                        bk = (cls + (pfx & 7) * 5) % B;
                    } else {
                        bk = 0;
                    }
                    size_t si = ((size_t)b * B + bk) * n_experts;
                    double* w = &W[mi][si];
                    double* g2 = &G2[mi][si];
                    double z = 0.0;
                    for (int ee = 0; ee < n_experts; ee++) z += w[ee] * (double)x[ee];
                    if (z > 15.0) z = 15.0;
                    if (z < -15.0) z = -15.0;
                    out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = (float)z;
                    double p = 1.0 / (1.0 + exp(-z));
                    double err = (double)ybit - p;
                    double lr = mode_lr[mi];
                    for (int ee = 0; ee < n_experts; ee++) {
                        double xe = (double)x[ee];
                        g2[ee] += xe * xe;
                        double nw = w[ee] + lr * err * xe / sqrt(g2[ee] + eps);
                        if (nw > 12.0) nw = 12.0;
                        if (nw < -12.0) nw = -12.0;
                        w[ee] = nw;
                    }
                }
                // Update bit-context maps after observing this bit.
                for (int om = 0; om < N_BIT_R; om++) {
                    int ord = BIT_ORD_R[om];
                    if (t < ord) continue;
                    u64 k = rich_bit_key(om, ord, b, pfx, s, t);
                    auto &ab = bit_maps[om][k];
                    if (ybit) { if (ab.second < 1000000000u) ab.second++; }
                    else { if (ab.first < 1000000000u) ab.first++; }
                }
                pfx = (pfx << 1) | ybit;
            }
            // Update byte/PPM/match maps after observing the full byte.
            for (int m = 0; m < N_BYTE_R; m++)
                if (bvalid[m]) byte_maps[m][bkeys[m]].add(y);
            for (int o = 1; o <= 8; o++)
                if (t >= o) ppm_maps[o][rich_ppm_key(o, s, t)].add(y);
            if (t >= 4) add_match(match4_map[h4], t, 16);
            if (t >= 8) add_match(match8_map[h8], t, 16);
        }
    }
    return 0;
}
} // namespace v74retr_rich

// ---- embedded retrieval kernel: v74retr_local ----
namespace v74retr_local {

using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;

struct SmallCounts {
    vector<pair<u8, u32>> v; // byte -> count (sorted after corpus build)
    inline void add(u8 c) {
        for (auto& p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) {
            if (v.empty()) v.reserve(4);
            v.push_back({c, 1});
        }
    }
};

static inline bool has_byte(const SmallCounts& sc, u8 b) {
    auto it = lower_bound(sc.v.begin(), sc.v.end(), b,
        [](const pair<u8, u32>& p, u8 val) { return p.first < val; });
    return it != sc.v.end() && it->first == b;
}

struct OrderData {
    int L = 0, nk = 0;
    vector<int> qid;
    vector<SmallCounts> dists; // sparse corpus next-byte distributions by id
    vector<u32> dtot;
    vector<int> ddist;
};

struct PresentRef {
    int oi, id;
    u32 totc;
    int distc;
    const SmallCounts* dc;
    const SmallCounts* lc;
};

static int sscf_corpus_local_mix_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_ch, const double* alphas, const double* wlocals,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 1 || n_orders <= 0 || n_ch <= 0) return 1;
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus((size_t)clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    long long limit = clen - holdout;
    int max_order = 1;
    for (int i = 0; i < n_orders; i++) max_order = max(max_order, orders[i]);
    vector<u64> pow257((size_t)max(max_order + 2, 512));
    pow257[0] = 1;
    for (int i = 1; i < (int)pow257.size(); i++) pow257[i] = pow257[i-1] * 257ULL;
    const long long NB = (long long)N * T;
    vector<u8> calib(queries, queries + (size_t)NB);
    vector<OrderData> OD(n_orders);
    const bool prof = getenv("CLMIX_PROFILE") != nullptr;
    double t_start = prof ? 0.0 : 0.0;

    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<u64, int> mp;
        mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            u64 h = 0; const u8* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); }
                else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T)
                    h = (h - (u64)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            u32 BM = (1u << 23);
            while (BM < (u32)nk * 32u && BM < (1u << 28)) BM <<= 1;
            vector<u64> bloom((BM + 63) / 64, 0);
            auto bh = [&](u64 x) -> u32 {
                return (u32)((((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL)) & (u64)(BM - 1));
            };
            for (auto& kv : mp) { u32 x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.dists.resize(nk);
            od.dtot.assign(nk, 0);
            const bool use_dense = (nk <= 65536) || (L <= 4 && nk <= 1000000);
            vector<u32> dense;
            if (use_dense) dense.assign((size_t)nk * 256, 0);
            if (limit > L) {
                u64 h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        u32 x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) {
                                int id = it->second;
                                if (use_dense) {
                                    u32& cell = dense[(size_t)id * 256 + corpus[(size_t)pos]];
                                    if (cell < 0xffffffffu) cell++;
                                } else {
                                    od.dists[id].add(corpus[(size_t)pos]);
                                    if (od.dtot[id] < 0xffffffffu) od.dtot[id]++;
                                }
                            }
                        }
                    }
                    if (pos + 1 < limit)
                        h = (h - (u64)corpus[(size_t)(pos-L)] * pow257[L-1]) * 257ULL + corpus[(size_t)pos];
                }
            }
            od.ddist.assign(nk, 0);
            if (use_dense) {
                for (int id = 0; id < nk; id++) {
                    u32 tot = 0;
                    auto& v = od.dists[id].v;
                    const u32* rowc = &dense[(size_t)id * 256];
                    for (int c = 0; c < 256; c++) {
                        u32 cnt = rowc[c];
                        if (cnt) { v.push_back({(u8)c, cnt}); tot += cnt; }
                    }
                    od.dtot[id] = tot;
                    od.ddist[id] = (int)v.size();
                }
            } else {
                for (int id = 0; id < nk; id++) {
                    auto& v = od.dists[id].v;
                    if (v.empty()) continue;
                    sort(v.begin(), v.end(),
                         [](const pair<u8, u32>& a, const pair<u8, u32>& b) { return a.first < b.first; });
                    od.ddist[id] = (int)v.size();
                }
            }
        }
        OD[oi] = std::move(od);
    }
    double t_orders = prof ? 0.0 : 0.0;
    if (prof) fprintf(stderr, "[clmix] corpus_orders_sec %.3f\\n", t_orders - t_start);

    for (int row = 0; row < N; row++) {
        const u8* s = &calib[(size_t)row * T];
        vector<unordered_map<int, SmallCounts>> local(n_orders);
        for (int oi = 0; oi < n_orders; oi++) local[oi].reserve(T / 4 + 16);
        vector<double> acc((size_t)n_ch * 256, 0.0);
        vector<double> suffix((size_t)n_ch, 1.0);
        PresentRef present[128];
        double local_totl[128];
        int local_new[128];
        vector<double> cum(257);
        for (int i = 0; i < T; i++) {
            int maxL_used = 0; u32 maxcov = 0;
            int np = 0;
            for (int oi = 0; oi < n_orders && np < 128; oi++) {
                OrderData& od = OD[oi];
                int id = od.qid[(size_t)row * T + i];
                if (id < 0) continue;
                const SmallCounts* dc = od.ddist[id] ? &od.dists[id] : nullptr;
                auto lit = local[oi].find(id);
                const SmallCounts* lc = (lit != local[oi].end() && !lit->second.v.empty())
                                        ? &lit->second : nullptr;
                if (!dc && !lc) continue;
                PresentRef& rf = present[np];
                rf.oi = oi; rf.id = id;
                rf.totc = od.dtot[id]; rf.distc = od.ddist[id];
                rf.dc = dc; rf.lc = lc;
                if (od.L > maxL_used) maxL_used = od.L;
                if (rf.totc > maxcov) maxcov = rf.totc;
                double totl = 0.0; int lnew = 0;
                if (lc) {
                    for (const auto& pr : lc->v) {
                        totl += (double)pr.second;
                        if (dc) {
                            auto it = lower_bound(dc->v.begin(), dc->v.end(), pr.first,
                                [](const pair<u8, u32>& p, u8 val) { return p.first < val; });
                            if (it == dc->v.end() || it->first != pr.first) lnew++;
                        } else lnew++;
                    }
                }
                local_totl[np] = totl; local_new[np] = lnew;
                np++;
            }
            fill(acc.begin(), acc.end(), 0.0);
            fill(suffix.begin(), suffix.end(), 1.0);
            for (int p = np - 1; p >= 0; p--) {
                PresentRef& rf = present[p];
                double totl = local_totl[p];
                int lnew = local_new[p];
                for (int c = 0; c < n_ch; c++) {
                    double tot = (double)rf.totc;
                    int dist = rf.distc;
                    double wl = wlocals[c];
                    if (wl != 0.0 && rf.lc) {
                        tot += wl * totl;
                        dist += lnew;
                    }
                    double alpha = alphas[c];
                    if (alpha < 0.0) alpha = (-alpha) * (double)dist;
                    if (alpha < 1e-9) alpha = 1e-9;
                    double inv = 1.0 / (tot + alpha);
                    double a = alpha * inv, b = inv;
                    double weight = b * suffix[c];
                    double* ac = &acc[(size_t)c * 256];
                    if (rf.dc) {
                        for (const auto& pr : rf.dc->v)
                            ac[pr.first] += weight * (double)pr.second;
                    }
                    if (wl != 0.0 && rf.lc) {
                        double wwl = weight * wl;
                        for (const auto& pr : rf.lc->v)
                            ac[pr.first] += wwl * (double)pr.second;
                    }
                    suffix[c] *= a;
                }
            }
            int y = s[i];
            for (int c = 0; c < n_ch; c++) {
                double* ac = &acc[(size_t)c * 256];
                double init = suffix[c] * (1.0 / 256.0);
                cum[0] = 0.0;
                for (int v = 0; v < 256; v++) {
                    double pv = ac[v] + init;
                    ac[v] = pv;
                    cum[v+1] = cum[v] + pv;
                }
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[(((size_t)c * N + row) * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            if (out_meta) out_meta[(size_t)row * T + i] = (int32_t)((min(maxL_used, 255) << 24) |
                (maxcov > 0xffffff ? 0xffffff : maxcov));
            for (int oi = 0; oi < n_orders; oi++) {
                OrderData& od = OD[oi];
                int id = od.qid[(size_t)row * T + i];
                if (id >= 0) local[oi][id].add((u8)y);
            }
        }
    }
    if (prof) fprintf(stderr, "[clmix] row_phase_sec %.3f\\n", 0.0 - t_orders);
    return 0;
}
} // namespace v74retr_local


static const char* RAW_MAGIC = "BFCU2\n";
static const int CFG_VERSION = 2;

static inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static inline int64_t fbits(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4); return (int64_t)u;
}
static inline float bitsf(int64_t v) {
    uint32_t u = (uint32_t)v; float f = 0.0f; std::memcpy(&f, &u, 4); return f;
}

// ------------------------------- configuration -------------------------------
struct Cfg {
    int version = CFG_VERSION;
    // architecture
    int d_model = 256;
    int core_layers = 4;
    int core_heads = 4;
    int head_dim = 64;
    int mlp_hidden = 512;
    int conv_kernel = 5;
    int chunk = 128;
    int head_hid = 128;
    int feeder_dim = 128;
    int feeder_layers = 1;
    int feeder_kernel = 5;
    int feeder_mlp_hidden = 256;
    int fusion_hid = 128;
    int lex_concepts = 256;
    int lex_members = 8;
    int lex_key_dim = 16;
    int lex_top_concepts = 8;
    int lex_top_members = 4;
    int lex_chunk = 64;
    bool use_lexicon = true;
    // training
    int batch = 8;
    int seq = 512;
    int self_steps = 1000;
    int alt_steps = 1000;
    int alt_every = 100;
    int alt_start = 0; // 0 = wordnet-block first, 1 = self-block first
    int stage1_max_steps = 200;
    int stage1_check_every = 1;
    int eval_every = 100;
    int log_every = 20;
    int save_every = 0;
    int seed = 1337;
    int warmup = 100;
    int eval_segments = 16;
    int eval_len = 512;
    int threads = 0;
    bool amp = true;
    float lr = 4e-4f;
    float min_lr = 4e-5f;
    float weight_decay = 0.01f;
    float grad_clip = 1.0f;
    float stage1_lr = 1e-3f;
    float stage1_bit_acc = 0.95f;
    float stage1_exact_acc = 0.60f;
    float aux_core_weight = 1.0f;
    float dropout = 0.0f;

    vector<int64_t> to_i64() const {
        return {
            version, d_model, core_layers, core_heads, head_dim, mlp_hidden,
            conv_kernel, chunk, head_hid, feeder_dim, feeder_layers,
            feeder_kernel, feeder_mlp_hidden, fusion_hid, lex_concepts,
            lex_members, lex_key_dim, lex_top_concepts, lex_top_members,
            lex_chunk, use_lexicon ? 1 : 0, batch, seq, self_steps, alt_steps,
            alt_every, alt_start, stage1_max_steps, stage1_check_every,
            eval_every, log_every, save_every, seed, warmup, eval_segments,
            eval_len, threads, amp ? 1 : 0,
            fbits(lr), fbits(min_lr), fbits(weight_decay), fbits(grad_clip),
            fbits(stage1_lr), fbits(stage1_bit_acc), fbits(stage1_exact_acc),
            fbits(aux_core_weight), fbits(dropout)
        };
    }
    void from_i64(const Tensor& t) {
        auto v = t.to(torch::kCPU, torch::kLong).contiguous();
        const int64_t* a = v.data_ptr<int64_t>();
        int64_t n = v.numel();
        auto gi = [&](int i, int64_t d) -> int64_t { return i < n ? a[i] : d; };
        version = (int)gi(0, -1);
        if (version != CFG_VERSION) {
            throw std::runtime_error("unsupported BFCU config version");
        }
        d_model = (int)gi(1, d_model); core_layers = (int)gi(2, core_layers);
        core_heads = (int)gi(3, core_heads); head_dim = (int)gi(4, head_dim);
        mlp_hidden = (int)gi(5, mlp_hidden); conv_kernel = (int)gi(6, conv_kernel);
        chunk = (int)gi(7, chunk); head_hid = (int)gi(8, head_hid);
        feeder_dim = (int)gi(9, feeder_dim); feeder_layers = (int)gi(10, feeder_layers);
        feeder_kernel = (int)gi(11, feeder_kernel);
        feeder_mlp_hidden = (int)gi(12, feeder_mlp_hidden);
        fusion_hid = (int)gi(13, fusion_hid);
        lex_concepts = (int)gi(14, lex_concepts); lex_members = (int)gi(15, lex_members);
        lex_key_dim = (int)gi(16, lex_key_dim);
        lex_top_concepts = (int)gi(17, lex_top_concepts);
        lex_top_members = (int)gi(18, lex_top_members);
        lex_chunk = (int)gi(19, lex_chunk);
        use_lexicon = gi(20, use_lexicon ? 1 : 0) != 0;
        batch = (int)gi(21, batch); seq = (int)gi(22, seq);
        self_steps = (int)gi(23, self_steps); alt_steps = (int)gi(24, alt_steps);
        alt_every = (int)gi(25, alt_every); alt_start = (int)gi(26, alt_start);
        stage1_max_steps = (int)gi(27, stage1_max_steps);
        stage1_check_every = (int)gi(28, stage1_check_every);
        eval_every = (int)gi(29, eval_every); log_every = (int)gi(30, log_every);
        save_every = (int)gi(31, save_every); seed = (int)gi(32, seed);
        warmup = (int)gi(33, warmup); eval_segments = (int)gi(34, eval_segments);
        eval_len = (int)gi(35, eval_len); threads = (int)gi(36, threads);
        amp = gi(37, amp ? 1 : 0) != 0;
        lr = bitsf(gi(38, fbits(lr))); min_lr = bitsf(gi(39, fbits(min_lr)));
        weight_decay = bitsf(gi(40, fbits(weight_decay)));
        grad_clip = bitsf(gi(41, fbits(grad_clip)));
        stage1_lr = bitsf(gi(42, fbits(stage1_lr)));
        stage1_bit_acc = bitsf(gi(43, fbits(stage1_bit_acc)));
        stage1_exact_acc = bitsf(gi(44, fbits(stage1_exact_acc)));
        aux_core_weight = bitsf(gi(45, fbits(aux_core_weight)));
        dropout = bitsf(gi(46, fbits(dropout)));
    }
    void validate() const {
        if (d_model <= 0 || core_layers <= 0 || core_heads <= 0 || head_dim <= 0)
            throw std::runtime_error("invalid model dimensions");
        if (mlp_hidden <= 0 || conv_kernel <= 0 || chunk <= 0 || head_hid <= 0)
            throw std::runtime_error("invalid core hyperparameters");
        if (feeder_dim <= 0 || feeder_layers <= 0 || feeder_kernel <= 0 ||
            feeder_mlp_hidden <= 0 || fusion_hid <= 0)
            throw std::runtime_error("invalid feeder/fusion hyperparameters");
        if (use_lexicon && (lex_concepts <= 0 || lex_members <= 0 ||
                            lex_key_dim <= 0 || lex_top_concepts <= 0 ||
                            lex_top_members <= 0 || lex_chunk <= 0))
            throw std::runtime_error("invalid lexicon hyperparameters");
        if (batch <= 0 || seq <= 1) throw std::runtime_error("invalid batch/seq");
    }
};

struct Meta {
    int64_t global_step = 0;
    int64_t stage = 0;      // 0 noise, 1 self, 2 alt, 3 done
    int64_t stage_step = 0; // completed optimizer steps inside current stage
    double best_self_bpb = 1e9;
    double best_wordnet_bpb = 1e9;
    float stage1_bit_acc = 0.0f;
    float stage1_exact_acc = 0.0f;
    vector<int64_t> to_i64() const {
        return {2, global_step, stage, stage_step,
                fbits((float)best_self_bpb), fbits((float)best_wordnet_bpb),
                fbits(stage1_bit_acc), fbits(stage1_exact_acc)};
    }
    void from_i64(const Tensor& t) {
        auto v = t.to(torch::kCPU, torch::kLong).contiguous();
        const int64_t* a = v.data_ptr<int64_t>();
        int64_t n = v.numel();
        auto gi = [&](int i, int64_t d) -> int64_t { return i < n ? a[i] : d; };
        int ver = (int)gi(0, -1);
        if (ver != 2) return;
        global_step = gi(1, 0); stage = gi(2, 0); stage_step = gi(3, 0);
        best_self_bpb = bitsf(gi(4, fbits(1e9f)));
        best_wordnet_bpb = bitsf(gi(5, fbits(1e9f)));
        stage1_bit_acc = bitsf(gi(6, 0)); stage1_exact_acc = bitsf(gi(7, 0));
    }
};

// --------------------------------- args --------------------------------------
struct Args {
    string mode = "selftest";
    std::map<string, string> kv;
    bool has(const string& k) const { return kv.count(k) != 0; }
    string get(const string& k, const string& def = "") const {
        auto it = kv.find(k); return it == kv.end() ? def : it->second;
    }
    int64_t i(const string& k, int64_t def) const {
        auto it = kv.find(k); return it == kv.end() ? def : std::stoll(it->second);
    }
    float f(const string& k, float def) const {
        auto it = kv.find(k); return it == kv.end() ? def : std::stof(it->second);
    }
    bool b(const string& k, bool def) const {
        auto it = kv.find(k); if (it == kv.end()) return def;
        const string& v = it->second;
        return v == "1" || v == "true" || v == "yes" || v == "on";
    }
};
static bool is_bool_kv(const string& k) {
    static const std::set<string> names = {
        "amp", "no-amp", "no-lexicon", "lexicon", "with-text", "no-text",
        "online-ngram", "online-bayes", "online-mix", "help", "all",
        "shuffle", "no-shuffle", "protect-lines", "dropout", "no-dropout",
        "fresh-optimizer", "no-online-bayes", "no-online-residual", "greedy",
        "expand-hex", "include-opt", "single-epoch", "bom", "no-bom",
        "cuda-graph", "approx-concept"
    };
    return names.count(k) != 0 || k.rfind("no-", 0) == 0;
}
static Args parse_args(int argc, char** argv) {
    Args a;
    vector<string> pos;
    for (int i = 1; i < argc; ++i) {
        string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            string k = s.substr(2);
            auto eq = k.find('=');
            if (eq != string::npos) {
                a.kv[k.substr(0, eq)] = k.substr(eq + 1);
            } else if (is_bool_kv(k)) {
                a.kv[k] = "1";
            } else if (i + 1 < argc && string(argv[i + 1]).rfind("--", 0) != 0) {
                a.kv[k] = argv[++i];
            } else {
                a.kv[k] = "1";
            }
        } else {
            pos.push_back(s);
        }
    }
    if (!pos.empty()) a.mode = pos[0];
    return a;
}

static void apply_cfg_args(Cfg& c, const Args& a) {
    auto seti = [&](const char* k, int& v) { if (a.has(k)) v = (int)a.i(k, v); };
    seti("d-model", c.d_model); seti("core-layers", c.core_layers);
    seti("core-heads", c.core_heads); seti("head-dim", c.head_dim);
    seti("mlp-hidden", c.mlp_hidden); seti("conv-kernel", c.conv_kernel);
    seti("chunk", c.chunk); seti("head-hid", c.head_hid);
    seti("feeder-dim", c.feeder_dim); seti("feeder-layers", c.feeder_layers);
    seti("feeder-kernel", c.feeder_kernel);
    seti("feeder-mlp-hidden", c.feeder_mlp_hidden);
    seti("fusion-hid", c.fusion_hid);
    seti("lex-concepts", c.lex_concepts); seti("lex-members", c.lex_members);
    seti("lex-key-dim", c.lex_key_dim);
    seti("lex-top-concepts", c.lex_top_concepts);
    seti("lex-top-members", c.lex_top_members);
    seti("lex-chunk", c.lex_chunk);
    if (a.has("no-lexicon")) c.use_lexicon = false;
    if (a.has("lexicon")) c.use_lexicon = a.b("lexicon", c.use_lexicon);
    if (a.has("lex-concepts") && c.lex_concepts <= 0) c.use_lexicon = false;
    seti("batch", c.batch); seti("seq", c.seq);
    seti("self-steps", c.self_steps); seti("alt-steps", c.alt_steps);
    seti("alt-every", c.alt_every);
    if (a.has("alt-start")) {
        string s = a.get("alt-start", "wordnet");
        c.alt_start = (s == "self") ? 1 : 0;
    }
    seti("stage1-max-steps", c.stage1_max_steps);
    seti("stage1-check-every", c.stage1_check_every);
    seti("eval-every", c.eval_every); seti("log-every", c.log_every);
    seti("save-every", c.save_every); seti("seed", c.seed);
    seti("warmup", c.warmup); seti("eval-segments", c.eval_segments);
    seti("eval-len", c.eval_len); seti("threads", c.threads);
    if (a.has("no-amp")) c.amp = false;
    if (a.has("amp")) c.amp = a.b("amp", c.amp);
    auto setf = [&](const char* k, float& v) { if (a.has(k)) v = a.f(k, v); };
    setf("lr", c.lr); setf("min-lr", c.min_lr);
    setf("weight-decay", c.weight_decay); setf("grad-clip", c.grad_clip);
    setf("stage1-lr", c.stage1_lr);
    setf("stage1-bit-acc", c.stage1_bit_acc);
    setf("stage1-exact-acc", c.stage1_exact_acc);
    setf("aux-core-weight", c.aux_core_weight);
    setf("dropout", c.dropout);
    if (a.has("steps")) { c.self_steps = (int)a.i("steps", c.self_steps); }
    c.validate();
}

// ------------------------------ raw tensors ----------------------------------
static void write_raw_file(const string& path, const std::map<string, Tensor>& P) {
    string tmp = path + ".tmp";
    std::ofstream f(tmp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write raw " + tmp);
    f.write(RAW_MAGIC, 6);
    uint32_t n = (uint32_t)P.size();
    f.write((const char*)&n, 4);
    for (auto& kv : P) {
        Tensor t = kv.second.detach().to(torch::kCPU).contiguous();
        const string& name = kv.first;
        uint16_t nl = (uint16_t)name.size();
        f.write((const char*)&nl, 2);
        f.write(name.data(), nl);
        uint8_t dt = (t.scalar_type() == torch::kInt64) ? 1 : 0;
        if (t.scalar_type() == torch::kBool) dt = 1;
        auto tf = (t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kInt64)
                  ? t : (dt == 1 ? t.to(torch::kInt64) : t.to(torch::kFloat32));
        uint8_t nd = (uint8_t)tf.dim();
        f.write((const char*)&dt, 1); f.write((const char*)&nd, 1);
        for (int64_t j = 0; j < tf.dim(); ++j) {
            int64_t d = tf.size(j); f.write((const char*)&d, 8);
        }
        size_t nb = (size_t)tf.numel() * (dt == 1 ? 8 : 4);
        f.write((const char*)tf.data_ptr(), nb);
    }
    f.flush();
    if (!f) throw std::runtime_error("write failed for " + tmp);
    f.close();
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("cannot rename raw checkpoint");
}

static void read_raw_file(const string& path, std::map<string, Tensor>& out, Cfg& cfg) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open raw " + path);
    char magic[6]; f.read(magic, 6);
    if (!f || memcmp(magic, RAW_MAGIC, 6) != 0)
        throw std::runtime_error("bad bitfirst raw magic");
    uint32_t n = 0; f.read((char*)&n, 4);
    if (!f) throw std::runtime_error("truncated raw header");
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t nl = 0; f.read((char*)&nl, 2);
        if (!f) throw std::runtime_error("truncated raw name");
        string name(nl, '\0'); f.read(&name[0], nl);
        uint8_t dt = 0, nd = 0; f.read((char*)&dt, 1); f.read((char*)&nd, 1);
        if (!f) throw std::runtime_error("truncated raw tensor header");
        vector<int64_t> shape(nd);
        for (int j = 0; j < nd; ++j) f.read((char*)&shape[j], 8);
        int64_t numel = 1; for (auto d : shape) numel *= d;
        if (dt == 0) {
            vector<char> buf((size_t)numel * 4); f.read(buf.data(), buf.size());
            if (!f) throw std::runtime_error("truncated raw tensor data");
            auto t = torch::from_blob(buf.data(), shape,
                                      torch::TensorOptions().dtype(torch::kFloat32)).clone();
            if (name == "__cfg") cfg.from_i64(t);
            out[name] = t;
        } else if (dt == 1) {
            vector<char> buf((size_t)numel * 8); f.read(buf.data(), buf.size());
            if (!f) throw std::runtime_error("truncated raw tensor data");
            auto t = torch::from_blob(buf.data(), shape,
                                      torch::TensorOptions().dtype(torch::kInt64)).clone();
            if (name == "__cfg") cfg.from_i64(t);
            out[name] = t;
        } else {
            throw std::runtime_error("unknown raw dtype");
        }
    }
}

// ------------------------------ bit tables -----------------------------------
static uint8_t BIT_REV[256];
static float BIT_VAL[256][8];
static void init_bit_tables() {
    for (int i = 0; i < 256; ++i) {
        int r = 0;
        for (int b = 0; b < 8; ++b) {
            int bit = (i >> (7 - b)) & 1;
            BIT_VAL[i][b] = (float)bit;
            r = (r << 1) | ((i >> b) & 1);
        }
        BIT_REV[i] = (uint8_t)r;
    }
}

// ------------------------------- helpers -------------------------------------
static inline Tensor lin(const Tensor& x, const Tensor& w, const Tensor& b) {
    return x.matmul(w.t()) + b;
}
static inline Tensor lin_nb(const Tensor& x, const Tensor& w) {
    return x.matmul(w.t());
}
static inline Tensor l2norm(const Tensor& x, int dim, float eps = 1e-6f) {
    auto n = x.norm(2, dim, true).clamp_min(eps);
    return x / n;
}
static inline Tensor layer_norm_t(const Tensor& x, const Tensor& w, const Tensor& b,
                                  float eps = 1e-5f) {
    std::vector<int64_t> ns{x.size(-1)};
    return torch::layer_norm(x, ns, w, b, eps);
}
static inline Tensor logsumexp_last(const Tensor& x) {
    auto mx = x.max(-1, true);
    auto m = std::get<0>(mx);
    return (x - m).exp().sum(-1).log() + m.squeeze(-1);
}
static inline Tensor swiglu(const Tensor& x, const Tensor& w13, const Tensor& b13,
                            const Tensor& w2, const Tensor& b2) {
    auto v = lin(x, w13, b13);
    auto parts = v.chunk(2, -1);
    return lin(torch::silu(parts[0]) * parts[1], w2, b2);
}

static Tensor causal_dwconv_gated(const Tensor& x, const Tensor& conv_w,
                                  const Tensor& conv_b, const Tensor& proj_w,
                                  int kernel) {
    int B = x.size(0), T = x.size(1), D = x.size(2);
    auto xt = x.transpose(1, 2).contiguous();
    if (kernel > 1) {
        auto z = torch::zeros({B, D, kernel - 1}, xt.options());
        xt = torch::cat({z, xt}, 2);
    }
    static const int64_t s1[1] = {1}, s0[1] = {0};
    auto cv = torch::conv1d(xt, conv_w.unsqueeze(1), conv_b,
                            at::IntArrayRef(s1, 1), at::IntArrayRef(s0, 1),
                            at::IntArrayRef(s1, 1), D); // [B,D,T]
    auto y = torch::silu(cv).transpose(1, 2).contiguous(); // [B,T,D]
    auto vg = lin_nb(x, proj_w);
    auto parts = vg.chunk(2, -1);
    return (parts[0] + y) * torch::sigmoid(parts[1]);
}

static Tensor causal_dilated_gated(const Tensor& x, const string& p,
                                   const std::map<string, Tensor>& W,
                                   int kernel, int D) {
    static const int DILS[4] = {1, 2, 4, 8};
    int B = x.size(0), T = x.size(1);
    auto xt = x.transpose(1, 2).contiguous();
    vector<Tensor> ys;
    for (int i = 0; i < 4; ++i) {
        auto h = xt;
        int pad = (kernel - 1) * DILS[i];
        if (pad > 0) {
            auto z = torch::zeros({B, D, pad}, xt.options());
            h = torch::cat({z, h}, 2);
        }
        static const int64_t s1[1] = {1}, s0[1] = {0};
        int64_t dil = DILS[i];
        auto cv = torch::conv1d(h, W.at(p + ".dil_w_" + std::to_string(i)).unsqueeze(1),
                                W.at(p + ".dil_b_" + std::to_string(i)),
                                at::IntArrayRef(s1, 1), at::IntArrayRef(s0, 1),
                                at::IntArrayRef(&dil, 1), D);
        ys.push_back(torch::silu(cv).transpose(1, 2).contiguous());
    }
    auto cat = torch::cat(ys, -1); // [B,T,4D]
    auto vg = lin_nb(cat, W.at(p + ".dil_mix_w"));
    auto parts = vg.chunk(2, -1);
    return parts[0] * torch::sigmoid(parts[1]);
}

static Tensor byte_logits_to_bit_logits(const Tensor& bl, const Tensor& target_bits) {
    // bl [B,T,256] logits -> conditional bit logits [B,T,8] using target
    // prefix bits < b only.
    int B = bl.size(0), T = bl.size(1);
    auto lp = torch::log_softmax(bl.to(torch::kFloat32), -1);
    Tensor prefix = torch::zeros({B, T}, bl.options().dtype(torch::kLong));
    vector<Tensor> outs;
    for (int b = 0; b < 8; ++b) {
        int half = 1 << (7 - b), groups = 1 << b;
        auto g = lp.reshape({B, T, groups, 2, half});
        auto idx = prefix.reshape({B, T, 1, 1, 1}).expand({B, T, 1, 2, half});
        auto sel = g.gather(2, idx).squeeze(2); // [B,T,2,half]
        auto lse0 = logsumexp_last(sel.select(2, 0));
        auto lse1 = logsumexp_last(sel.select(2, 1));
        outs.push_back(lse1 - lse0);
        if (b < 7) {
            prefix = prefix * 2 +
                     (target_bits.select(2, b) > 0.5).to(torch::kLong);
        }
    }
    return torch::stack(outs, -1);
}

static void byte_dist_to_bit_logits_cpu(const float* dist, int observed_byte,
                                        float* out, float clip = 8.0f) {
    double cs[257]; cs[0] = 0.0;
    for (int i = 0; i < 256; ++i) cs[i + 1] = cs[i] + (double)dist[i];
    int pfx = 0;
    for (int b = 0; b < 8; ++b) {
        int width = 1 << (8 - b), lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
        double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
        double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
        if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
        double z = std::log(p1 / (1.0 - p1));
        if (z < -clip) z = -clip; if (z > clip) z = clip;
        out[b] = (float)z;
        pfx = (pfx << 1) | ((observed_byte >> (7 - b)) & 1);
    }
}

// --------------------- native causal online experts --------------------------
// Salvaged from the old sscf_unified.py architecture:
//   * AdaGrad logistic residual online_mix
//   * causal Bayesian probability-space mixture (single + multi-scale)
//   * strictly causal online context-order n-gram bit expert
static void online_mix_cpu(const float* X, int64_t T, int D, const float* y,
                           const float* zbase, float lr, float eps,
                           const float* initw, float* outz) {
    vector<float> w(D, 0.0f), ag(D, eps);
    if (initw) for (int d = 0; d < D; ++d) w[d] = initw[d];
    for (int64_t t = 0; t < T; ++t) {
        const float* x = X + t * D;
        double delta = 0.0;
        for (int d = 0; d < D; ++d) delta += (double)w[d] * x[d];
        double z = (double)zbase[t] + delta;
        if (z > 20.0) z = 20.0; else if (z < -20.0) z = -20.0;
        outz[t] = (float)z;
        double p = 1.0 / (1.0 + std::exp(-z));
        double err = (double)y[t] - p;
        for (int d = 0; d < D; ++d) {
            double v = x[d];
            ag[d] += (float)(v * v);
            w[d] += (float)(lr * err * v / std::sqrt((double)ag[d]));
        }
    }
}
static void bayes_norm_logw(vector<double>& lw) {
    double m = lw[0];
    for (double v : lw) if (v > m) m = v;
    double s = 0.0;
    for (double v : lw) s += std::exp2(v - m);
    double ls = m + std::log2(s);
    for (double& v : lw) v -= ls;
}
static void bayes_mix_cpu(const float* z, int E, int64_t T, const float* y,
                          float alpha, float gamma, const float* init_bias,
                          float* outz) {
    if (E <= 0 || T <= 0) return;
    vector<double> lw(E, 0.0), pe(E, 0.0);
    for (int e = 0; e < E; ++e) lw[e] = init_bias ? (double)init_bias[e] : 0.0;
    bayes_norm_logw(lw);
    const double INV_LN2 = 1.4426950408889634074;
    for (int64_t t = 0; t < T; ++t) {
        double pmix = 0.0;
        for (int e = 0; e < E; ++e) {
            double ze = z[(size_t)e * T + t];
            if (ze > 30.0) ze = 30.0; else if (ze < -30.0) ze = -30.0;
            double p = 1.0 / (1.0 + std::exp(-ze));
            pe[e] = p;
            pmix += std::exp2(lw[e]) * p;
        }
        if (pmix < 1e-9) pmix = 1e-9;
        if (pmix > 1.0 - 1e-9) pmix = 1.0 - 1e-9;
        outz[t] = (float)std::log(pmix / (1.0 - pmix));
        double yt = y[t] > 0.5f ? 1.0 : 0.0;
        for (int e = 0; e < E; ++e) {
            double pt = yt > 0.5 ? pe[e] : (1.0 - pe[e]);
            if (pt < 1e-12) pt = 1e-12;
            lw[e] += (double)alpha * std::log(pt) * INV_LN2;
        }
        bayes_norm_logw(lw);
        if (gamma < 1.0f) {
            for (int e = 0; e < E; ++e) lw[e] *= (double)gamma;
            bayes_norm_logw(lw);
        }
    }
}

// Strictly causal adaptive byte-context expert over observed bytes.  Outputs
// [n_alphas, T, 8] bit logits; at position i it uses only bytes < i.
static void adaptive_ngram_bits(const uint8_t* s, int T,
                                const vector<int>& orders,
                                const vector<double>& alphas,
                                vector<float>& out_bits) {
    int NO = (int)orders.size(), NA = (int)alphas.size();
    out_bits.assign((size_t)NA * T * 8, 0.0f);
    if (T <= 0 || NO <= 0 || NA <= 0) return;
    int maxT = T + 2;
    vector<uint64_t> pow257(maxT + 1); pow257[0] = 1;
    for (int i = 1; i <= maxT; ++i) pow257[i] = pow257[i - 1] * 257ULL;
    vector<int> qid((size_t)NO * T, -1);
    vector<int> nk(NO, 0);
    for (int oi = 0; oi < NO; ++oi) {
        int L = orders[oi];
        if (L <= 0 || L >= T) continue;
        std::unordered_map<uint64_t, int> mp;
        mp.reserve((size_t)T * 2 + 10);
        uint64_t h = 0;
        for (int i = 0; i < L; ++i) h = h * 257ULL + (uint64_t)s[i] + 1ULL;
        for (int i = L; i < T; ++i) {
            auto it = mp.find(h); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); }
            else id = it->second;
            qid[(size_t)oi * T + i] = id;
            if (i + 1 < T) {
                h = (h - ((uint64_t)s[i - L] + 1ULL) * pow257[L - 1]) * 257ULL +
                    (uint64_t)s[i] + 1ULL;
            }
        }
        nk[oi] = (int)mp.size();
    }
    vector<vector<uint32_t>> counts(NO);
    vector<vector<uint32_t>> tots(NO);
    vector<vector<uint16_t>> dists(NO);
    for (int oi = 0; oi < NO; ++oi) {
        counts[oi].assign((size_t)nk[oi] * 256, 0);
        tots[oi].assign(nk[oi], 0);
        dists[oi].assign(nk[oi], 0);
    }
    vector<double> p((size_t)NA * 256), cum(257);
    for (int i = 0; i < T; ++i) {
        for (int c = 0; c < NA; ++c)
            for (int v = 0; v < 256; ++v) p[(size_t)c * 256 + v] = 1.0 / 256.0;
        for (int oi = 0; oi < NO; ++oi) {
            int id = qid[(size_t)oi * T + i];
            if (id < 0) continue;
            uint32_t tot = tots[oi][id];
            if (tot == 0) continue;
            int dist = (int)dists[oi][id];
            const uint32_t* cnt = &counts[oi][(size_t)id * 256];
            for (int c = 0; c < NA; ++c) {
                double alpha = alphas[c];
                if (alpha < 0.0) alpha = (-alpha) * (double)dist;
                double inv = 1.0 / ((double)tot + alpha);
                double* pp = &p[(size_t)c * 256];
                for (int v = 0; v < 256; ++v)
                    pp[v] = ((double)cnt[v] + alpha * pp[v]) * inv;
            }
        }
        int y = s[i];
        for (int c = 0; c < NA; ++c) {
            const double* pp = &p[(size_t)c * 256];
            cum[0] = 0.0;
            for (int v = 0; v < 256; ++v) cum[v + 1] = cum[v] + pp[v];
            int pfx = 0;
            for (int bit = 0; bit < 8; ++bit) {
                int width = 1 << (8 - bit), lo = pfx * width,
                    mid = lo + (width >> 1), hi = lo + width;
                double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                double z = std::log(p1 / (1.0 - p1));
                if (z < -8.0) z = -8.0; if (z > 8.0) z = 8.0;
                out_bits[(((size_t)c * T + i) * 8) + bit] = (float)z;
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
        }
        for (int oi = 0; oi < NO; ++oi) {
            int id = qid[(size_t)oi * T + i];
            if (id < 0) continue;
            uint32_t& cv = counts[oi][(size_t)id * 256 + s[i]];
            if (cv == 0) dists[oi][id]++;
            cv++; tots[oi][id]++;
        }
    }
}

// ------------------------------ parameters -----------------------------------
static bool is_trainable(const string& n) {
    if (n.rfind("__", 0) == 0) return false;
    if (n.rfind("lex_member_keys", 0) == 0) return false;
    if (n.rfind("lex_concept_used", 0) == 0) return false;
    if (n.rfind("lex_member_targets", 0) == 0) return false;
    if (n.rfind("lex_member_valid", 0) == 0) return false;
    return true;
}

// ------------------------------- model ---------------------------------------
struct BitFirstModel {
    Cfg cfg;
    torch::Device dev;
    std::map<string, Tensor> W;
    vector<uint8_t> lex_used;
    int lex_used_count = 0;
    int lex_next_free = 0;
    bool training = false;

    BitFirstModel(const Cfg& c, torch::Device d) : cfg(c), dev(d) { init(); }

    Tensor drop(const Tensor& x) {
        if (training && cfg.dropout > 0.0f)
            return torch::dropout(x, cfg.dropout, true);
        return x;
    }

    Tensor param(const string& n, vector<int64_t> shape, float scale = 0.02f,
                 int mode = 0) {
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        Tensor t;
        if (mode == 1) t = torch::zeros(shape, opts);
        else if (mode == 2) t = torch::ones(shape, opts);
        else if (mode == 3) { t = torch::zeros(shape, opts); t.fill_(scale); }
        else t = torch::randn(shape, opts) * scale;
        if (is_trainable(n)) t.set_requires_grad(true);
        W[n] = t;
        return W[n];
    }
    Tensor zero(const string& n, vector<int64_t> shape) {
        auto t = torch::zeros(shape,
                              torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (is_trainable(n)) t.set_requires_grad(true);
        W[n] = t; return W[n];
    }
    Tensor ones(const string& n, vector<int64_t> shape) {
        auto t = torch::ones(shape,
                             torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        if (is_trainable(n)) t.set_requires_grad(true);
        W[n] = t; return W[n];
    }

    void init() {
        torch::NoGradGuard ng;
        torch::manual_seed(cfg.seed);
        int D = cfg.d_model, H = cfg.core_heads, Dh = cfg.head_dim;
        int inner = H * Dh;
        int MLP = cfg.mlp_hidden, FD = cfg.feeder_dim, FM = cfg.feeder_mlp_hidden;
        int Hh = cfg.head_hid;
        float sc = 1.0f / std::sqrt((float)D);
        float sc_inner = 1.0f / std::sqrt((float)std::max(1, inner));
        float sc_fd = 1.0f / std::sqrt((float)FD);
        float sc_hh = 1.0f / std::sqrt((float)Hh);
        // bit encoder
        param("bitenc1_w", {D, 8}, 0.1f); zero("bitenc1_b", {D});
        param("bitenc2_w", {D, D}, sc); zero("bitenc2_b", {D});
        ones("bitenc_norm_w", {D}); zero("bitenc_norm_b", {D});
        // core blocks
        for (int l = 0; l < cfg.core_layers; ++l) {
            string p = "core.l" + std::to_string(l);
            ones(p + ".norm1_w", {D}); zero(p + ".norm1_b", {D});
            ones(p + ".norm2_w", {D}); zero(p + ".norm2_b", {D});
            ones(p + ".norm3_w", {D}); zero(p + ".norm3_b", {D});
            param(p + ".conv_w", {D, (int64_t)cfg.conv_kernel}, 0.05f);
            zero(p + ".conv_b", {D});
            param(p + ".conv_proj_w", {2 * D, D}, sc);
            param(p + ".alpha_conv", {1}, 0.05f, 3);
            param(p + ".qkv_w", {3 * inner, D}, sc_inner);
            param(p + ".out_gate_w", {inner, D}, sc_inner);
            param(p + ".out_proj_w", {D, inner}, sc_inner);
            param(p + ".decay_w", {H, D}, 0.02f);
            param(p + ".decay_b", {H}, -4.6f, 3);
            param(p + ".alpha_gla", {1}, 0.05f, 3);
            param(p + ".mlp13_w", {2 * MLP, D}, sc);
            zero(p + ".mlp13_b", {2 * MLP});
            param(p + ".mlp2_w", {D, MLP}, sc);
            zero(p + ".mlp2_b", {D});
            param(p + ".alpha_mlp", {1}, 0.05f, 3);
        }
        ones("core.out_norm_w", {D}); zero("core.out_norm_b", {D});
        // conditional bit head
        param("head_h_proj_w", {Hh, D}, sc); zero("head_h_proj_b", {Hh});
        param("head_prefix_w", {Hh, 8}, 0.05f);
        param("head_bit_pos", {8, Hh}, 0.02f);
        param("head_net_w", {Hh, Hh}, sc_hh); zero("head_net_b", {Hh});
        param("head_out_w", {8, Hh}, sc_hh); zero("head_out_b", {8});
        // fresh feeders
        for (const string& pref : {string("nt"), string("bt")}) {
            param(pref + ".in_w", {FD, 8}, 0.1f); zero(pref + ".in_b", {FD});
            param(pref + ".mid_w", {FD, FD}, sc_fd); zero(pref + ".mid_b", {FD});
            ones(pref + ".norm0_w", {FD}); zero(pref + ".norm0_b", {FD});
            for (int l = 0; l < cfg.feeder_layers; ++l) {
                string p = pref + ".l" + std::to_string(l);
                ones(p + ".ln1_w", {FD}); zero(p + ".ln1_b", {FD});
                ones(p + ".ln2_w", {FD}); zero(p + ".ln2_b", {FD});
                if (pref == "bt") {
                    for (int i = 0; i < 4; ++i) {
                        param(p + ".dil_w_" + std::to_string(i),
                              {FD, (int64_t)cfg.feeder_kernel}, 0.05f);
                        zero(p + ".dil_b_" + std::to_string(i), {FD});
                    }
                    param(p + ".dil_mix_w", {2 * FD, 4 * FD},
                          1.0f / std::sqrt((float)(4 * FD)));
                } else {
                    param(p + ".conv_w", {FD, (int64_t)cfg.feeder_kernel}, 0.05f);
                    zero(p + ".conv_b", {FD});
                    param(p + ".conv_proj_w", {2 * FD, FD}, sc_fd);
                }
                param(p + ".alpha_conv", {1}, 0.05f, 3);
                param(p + ".mlp13_w", {2 * FM, FD}, sc_fd);
                zero(p + ".mlp13_b", {2 * FM});
                param(p + ".mlp2_w", {FD, FM}, sc_fd);
                zero(p + ".mlp2_b", {FD});
                param(p + ".alpha_mlp", {1}, 0.05f, 3);
            }
            ones(pref + ".out_norm_w", {FD}); zero(pref + ".out_norm_b", {FD});
        }
        // fusion head
        int fin = D + 2 * FD;
        param("fusion_w1", {cfg.fusion_hid, fin}, 1.0f / std::sqrt((float)fin));
        zero("fusion_b1", {cfg.fusion_hid});
        param("fusion_w2", {cfg.fusion_hid, cfg.fusion_hid},
              1.0f / std::sqrt((float)cfg.fusion_hid));
        zero("fusion_b2", {cfg.fusion_hid});
        param("fusion_w3", {8, cfg.fusion_hid}, 0.02f);
        zero("fusion_b3", {8});
        // compact hierarchical concept lexicon
        if (cfg.use_lexicon) {
            int C = cfg.lex_concepts, P = cfg.lex_members, K = cfg.lex_key_dim;
            param("lex_query_w", {K, D}, sc);
            zero("lex_query_b", {K});
            zero("lex_concept_keys", {C, K});
            zero("lex_member_keys", {C, P, K});
            W.at("lex_member_keys").set_requires_grad(false);
            zero("lex_concept_used", {C});
            W.at("lex_concept_used").fill_(0.0f);
            W.at("lex_concept_used").set_requires_grad(false);
            auto mt = torch::full({C, P}, -1.0f,
                                  torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            W["lex_member_targets"] = mt;
            zero("lex_member_valid", {C, P});
            W.at("lex_member_valid").set_requires_grad(false);
            zero("lex_read_gate", {8});
            param("lex_log_temp", {1}, (float)std::log(8.0), 3);
            param("lex_member_temp", {1}, (float)std::log(8.0), 3);
            zero("lex_trust_w", {D}); zero("lex_trust_b", {1});
            param("lex_sim_scale", {1}, 0.0f, 3);
            param("lex_sim_bias", {1}, 0.0f, 3);
            zero("lex_unknown_w", {D}); zero("lex_unknown_b", {1});
        }
    }

    void lex_rebuild_state() {
        if (!cfg.use_lexicon) return;
        lex_used.assign(cfg.lex_concepts, 0);
        lex_used_count = 0;
        lex_next_free = cfg.lex_concepts;
        auto u = W.at("lex_concept_used").to(torch::kCPU, torch::kFloat32).contiguous();
        const float* ptr = u.data_ptr<float>();
        for (int i = 0; i < cfg.lex_concepts; ++i) {
            if (ptr[i] > 0.0f) { lex_used[i] = 1; lex_used_count++; }
            else if (lex_next_free == cfg.lex_concepts) lex_next_free = i;
        }
    }

    Tensor gla_forward(const Tensor& x, const string& p) {
        int B = x.size(0), T = x.size(1);
        int H = cfg.core_heads, Dh = cfg.head_dim;
        int inner = H * Dh;
        auto qkv = lin_nb(x, W.at(p + ".qkv_w")); // [B,T,3*inner]
        qkv = qkv.reshape({B, T, 3, H, Dh});
        auto q = qkv.select(2, 0).transpose(1, 2) * (1.0f / std::sqrt((float)Dh));
        auto k = qkv.select(2, 1).transpose(1, 2);
        auto v = qkv.select(2, 2).transpose(1, 2);
        auto raw = lin(x, W.at(p + ".decay_w"), W.at(p + ".decay_b")).transpose(1, 2);
        auto log_decay = -torch::softplus(raw).clamp_min(5e-5f).clamp_max(8.0f);
        auto qf = q.to(torch::kFloat32);
        auto kf = k.to(torch::kFloat32);
        auto vf = v.to(torch::kFloat32);
        auto gf = log_decay.to(torch::kFloat32);
        Tensor state = torch::zeros({B, H, Dh, Dh}, qf.options());
        vector<Tensor> outs;
        int C = std::max(1, cfg.chunk);
        for (int s = 0; s < T; s += C) {
            int e = std::min(T, s + C);
            int L = e - s;
            auto qc = qf.slice(2, s, e);
            auto kc = kf.slice(2, s, e);
            auto vc = vf.slice(2, s, e);
            auto gc = gf.slice(2, s, e);
            auto G = gc.cumsum(-1);
            auto diff = G.unsqueeze(-1) - G.unsqueeze(-2);
            auto ar = torch::arange(L, qf.options().dtype(torch::kLong));
            auto mask = (ar.unsqueeze(1) >= ar.unsqueeze(0))
                            .to(qf.dtype()).reshape({1, 1, L, L});
            auto decay = torch::exp(diff.clamp_max(0.0f)) * mask;
            auto scores = torch::matmul(qc, kc.transpose(-1, -2)) * decay;
            auto intra = torch::matmul(scores, vc);
            auto cross = torch::matmul(qc, state) *
                         torch::exp(G).unsqueeze(-1);
            outs.push_back(intra + cross);
            auto glast = G.select(2, L - 1); // [B,H]
            auto scale = torch::exp((glast.unsqueeze(-1) - G).clamp_max(0.0f));
            auto k_scaled = kc * scale.unsqueeze(-1);
            state = state * torch::exp(glast).reshape({B, H, 1, 1}) +
                    torch::matmul(k_scaled.transpose(-1, -2), vc);
        }
        auto y = torch::cat(outs, 2).transpose(1, 2).contiguous()
                     .reshape({B, T, inner});
        auto gate = torch::sigmoid(lin_nb(x, W.at(p + ".out_gate_w")));
        y = y * gate.to(y.dtype());
        return lin_nb(y, W.at(p + ".out_proj_w"));
    }

    Tensor core_block(const Tensor& x, int l) {
        string p = "core.l" + std::to_string(l);
        auto h1 = layer_norm_t(x, W.at(p + ".norm1_w"), W.at(p + ".norm1_b"));
        auto c = causal_dwconv_gated(h1, W.at(p + ".conv_w"),
                                     W.at(p + ".conv_b"),
                                     W.at(p + ".conv_proj_w"), cfg.conv_kernel);
        auto x1 = x + W.at(p + ".alpha_conv") * drop(c);
        auto h2 = layer_norm_t(x1, W.at(p + ".norm2_w"), W.at(p + ".norm2_b"));
        auto m = gla_forward(h2, p);
        auto x2 = x1 + W.at(p + ".alpha_gla") * drop(m);
        auto h3 = layer_norm_t(x2, W.at(p + ".norm3_w"), W.at(p + ".norm3_b"));
        auto ml = swiglu(h3, W.at(p + ".mlp13_w"), W.at(p + ".mlp13_b"),
                         W.at(p + ".mlp2_w"), W.at(p + ".mlp2_b"));
        return x2 + W.at(p + ".alpha_mlp") * drop(ml);
    }

    Tensor encode_bits(const Tensor& input_bits) {
        auto x0 = torch::gelu(lin(input_bits.to(torch::kFloat32),
                                  W.at("bitenc1_w"), W.at("bitenc1_b")));
        x0 = layer_norm_t(lin(x0, W.at("bitenc2_w"), W.at("bitenc2_b")),
                          W.at("bitenc_norm_w"), W.at("bitenc_norm_b"));
        auto x = x0;
        for (int l = 0; l < cfg.core_layers; ++l) x = core_block(x, l);
        return layer_norm_t(x + x0, W.at("core.out_norm_w"),
                            W.at("core.out_norm_b"));
    }

    Tensor feeder_forward(const Tensor& input_bits, const string& pref, bool dilated) {
        int FD = cfg.feeder_dim;
        auto x0 = torch::gelu(lin(input_bits.to(torch::kFloat32),
                                  W.at(pref + ".in_w"), W.at(pref + ".in_b")));
        x0 = layer_norm_t(lin(x0, W.at(pref + ".mid_w"), W.at(pref + ".mid_b")),
                          W.at(pref + ".norm0_w"), W.at(pref + ".norm0_b"));
        auto x = x0;
        for (int l = 0; l < cfg.feeder_layers; ++l) {
            string p = pref + ".l" + std::to_string(l);
            auto h1 = layer_norm_t(x, W.at(p + ".ln1_w"), W.at(p + ".ln1_b"));
            Tensor c;
            if (dilated) c = causal_dilated_gated(h1, p, W, cfg.feeder_kernel, FD);
            else c = causal_dwconv_gated(h1, W.at(p + ".conv_w"), W.at(p + ".conv_b"),
                                         W.at(p + ".conv_proj_w"), cfg.feeder_kernel);
            auto x1 = x + W.at(p + ".alpha_conv") * drop(c);
            auto h2 = layer_norm_t(x1, W.at(p + ".ln2_w"), W.at(p + ".ln2_b"));
            auto ml = swiglu(h2, W.at(p + ".mlp13_w"), W.at(p + ".mlp13_b"),
                             W.at(p + ".mlp2_w"), W.at(p + ".mlp2_b"));
            x = x1 + W.at(p + ".alpha_mlp") * drop(ml);
        }
        return layer_norm_t(x + x0, W.at(pref + ".out_norm_w"),
                            W.at(pref + ".out_norm_b"));
    }

    Tensor bit_head_forward(const Tensor& h, const Tensor& target_bits) {
        int B = h.size(0), T = h.size(1), Hh = cfg.head_hid;
        auto hf = h.to(torch::kFloat32);
        auto u = lin(hf, W.at("head_h_proj_w"), W.at("head_h_proj_b"));
        auto pproj = torch::zeros_like(u);
        auto prefix_w = W.at("head_prefix_w");
        auto tf = target_bits.to(torch::kFloat32);
        vector<Tensor> logs;
        for (int b = 0; b < 8; ++b) {
            auto z = u + pproj + W.at("head_bit_pos").select(0, b).reshape({1, 1, Hh});
            auto a = torch::gelu(z);
            auto feat = torch::gelu(lin(a, W.at("head_net_w"), W.at("head_net_b")));
            auto lb = (feat * W.at("head_out_w").select(0, b).reshape({1, 1, Hh}))
                          .sum(-1) + W.at("head_out_b").select(0, b);
            logs.push_back(lb);
            if (b < 7) {
                auto bitcol = tf.select(2, b).reshape({B, T, 1});
                auto wcol = prefix_w.select(1, b).reshape({1, 1, Hh});
                pproj = pproj + bitcol * wcol;
            }
        }
        return torch::stack(logs, -1);
    }

    Tensor lex_read(const Tensor& h, const Tensor& target_bits) {
        int B = h.size(0), T = h.size(1), D = h.size(2);
        if (!cfg.use_lexicon) return torch::zeros({B, T, 8}, h.options());
        if (lex_used_count <= 0) return torch::zeros({B, T, 8}, h.options());
        int C = cfg.lex_concepts, P = cfg.lex_members, K = cfg.lex_key_dim;
        auto hcf = h.to(torch::kFloat32);
        auto qw = W.at("lex_query_w"), qb = W.at("lex_query_b");
        auto used_mask = W.at("lex_concept_used") > 0;
        auto ck = l2norm(W.at("lex_concept_keys").to(torch::kFloat32), -1);
        auto temp_c = torch::exp(W.at("lex_log_temp").to(torch::kFloat32)
                                     .clamp(-2.0f, 5.0f));
        auto temp_m = torch::exp(W.at("lex_member_temp").to(torch::kFloat32)
                                     .clamp(-2.0f, 5.0f));
        int kc = std::min(cfg.lex_top_concepts, std::max(1, lex_used_count));
        int km = std::min(cfg.lex_top_members, std::max(1, kc * P));
        vector<Tensor> outs;
        int chunk = std::max(1, cfg.lex_chunk);
        for (int s = 0; s < T; s += chunk) {
            int e = std::min(T, s + chunk);
            int t = e - s;
            auto hc = hcf.slice(1, s, e);
            auto q = l2norm(lin(hc, qw, qb), -1);
            auto scores = torch::matmul(q, ck.t()) * temp_c;
            scores = torch::where(used_mask.reshape({1, 1, C}), scores,
                                  torch::full_like(scores, -30000.0f));
            auto top = scores.topk(kc, -1);
            auto top_scores = std::get<0>(top);
            auto top_idx = std::get<1>(top); // [B,t,kc]
            auto lse = logsumexp_last(scores);
            auto cu = lin(hc, W.at("lex_unknown_w").reshape({1, D}),
                          W.at("lex_unknown_b")).squeeze(-1);
            auto lds = torch::stack(vector<Tensor>{lse, cu}, -1); // [B,t,2]
            auto log_denom = logsumexp_last(lds); // [B,t]
            auto top_pc = torch::exp(top_scores - log_denom.unsqueeze(-1));
            auto punk = torch::exp(cu - log_denom);
            auto flat_ti = top_idx.reshape({-1});
            auto mk = W.at("lex_member_keys")
                          .index_select(0, flat_ti)
                          .reshape({B, t, kc, P, K})
                          .to(torch::kFloat32);
            auto mv = W.at("lex_member_valid")
                          .index_select(0, flat_ti)
                          .reshape({B, t, kc, P});
            auto mt = W.at("lex_member_targets")
                          .index_select(0, flat_ti)
                          .reshape({B, t, kc, P})
                          .to(torch::kFloat32);
            auto ms = (mk * q.unsqueeze(2).unsqueeze(3)).sum(-1) * temp_m;
            ms = torch::where(mv > 0, ms, torch::full_like(ms, -30000.0f));
            int mcands = kc * P;
            auto flat_scores = ms.reshape({B, t, mcands});
            auto mtop = flat_scores.topk(km, -1);
            auto mw = torch::softmax(std::get<0>(mtop), -1);
            auto midx = std::get<1>(mtop);
            auto targets = mt.reshape({B, t, mcands}).gather(2, midx);
            auto mvalid = mv.reshape({B, t, mcands}).gather(2, midx);
            auto owner = top_pc.unsqueeze(-1).expand({B, t, kc, P})
                             .reshape({B, t, mcands});
            auto owner_sel = owner.gather(2, midx);
            auto wm = mw * owner_sel * (mvalid > 0).to(torch::kFloat32);
            wm = wm / wm.sum(-1, true).clamp_min(1e-9f);
            auto bl = torch::zeros({B, t, 256}, hcf.options());
            auto tidx = targets.clamp(0, 255).to(torch::kLong);
            bl.scatter_add_(2, tidx, wm * 4.0f);
            auto bit = byte_logits_to_bit_logits(
                bl, target_bits.slice(1, s, e).to(torch::kFloat32));
            auto cconf_raw = top_pc.select(2, 0).unsqueeze(-1);
            auto trust_logit = hc.matmul(W.at("lex_trust_w").reshape({D, 1})) +
                               W.at("lex_trust_b").reshape({1}) +
                               cconf_raw * W.at("lex_sim_scale") +
                               W.at("lex_sim_bias");
            auto trust = torch::sigmoid(trust_logit); // [B,t,1]
            auto gate = W.at("lex_read_gate").reshape({1, 1, 8});
            auto res = bit * (1.0f - punk.unsqueeze(-1)) * (gate * trust);
            outs.push_back(res);
        }
        if (outs.empty()) return torch::zeros({B, T, 8}, h.options());
        return torch::cat(outs, 1).to(h.dtype());
    }

    // Store every byte-prediction position into free concept chunks.
    int lex_write_full_definition(const Tensor& h_core, const Tensor& target_bytes,
                                  const string& policy = "reject") {
        if (!cfg.use_lexicon) return 0;
        auto hh = h_core.reshape({-1, cfg.d_model});
        auto tb = target_bytes.reshape({-1});
        int T = (int)std::min<int64_t>(hh.size(0), tb.size(0));
        if (T <= 0) return 0;
        hh = hh.slice(0, 0, T);
        tb = tb.slice(0, 0, T);
        int P = cfg.lex_members, K = cfg.lex_key_dim, C = cfg.lex_concepts;
        auto q = l2norm(lin(hh.to(torch::kFloat32), W.at("lex_query_w"),
                            W.at("lex_query_b")), -1);
        int n_chunks = (T + P - 1) / P;
        vector<int> free_ids;
        if ((int)lex_used.size() != C) lex_rebuild_state();
        int scan = lex_next_free;
        while ((int)free_ids.size() < n_chunks && scan < C) {
            if (!lex_used[scan]) free_ids.push_back(scan);
            ++scan;
        }
        if ((int)free_ids.size() < n_chunks) {
            if (policy == "reject") return 0;
            if (free_ids.empty()) return 0;
            n_chunks = (int)free_ids.size();
        }
        torch::NoGradGuard ng;
        int written = 0;
        for (int j = 0; j < n_chunks; ++j) {
            int cid = free_ids[j];
            int lo = j * P, hi = std::min(T, lo + P), nn = hi - lo;
            auto keys = q.slice(0, lo, hi).clone();
            auto mkrow = W.at("lex_member_keys").select(0, cid);
            mkrow.zero_();
            mkrow.slice(0, 0, nn).copy_(keys);
            auto mtrow = W.at("lex_member_targets").select(0, cid);
            mtrow.fill_(-1.0f);
            mtrow.slice(0, 0, nn).copy_(tb.slice(0, lo, hi).to(torch::kFloat32));
            auto mvrow = W.at("lex_member_valid").select(0, cid);
            mvrow.zero_();
            mvrow.slice(0, 0, nn).fill_(1.0f);
            auto ck = l2norm(keys.mean(0).unsqueeze(0), -1).squeeze(0);
            W.at("lex_concept_keys").select(0, cid).copy_(ck);
            W.at("lex_concept_used").select(0, cid).fill_(1.0f);
            lex_used[cid] = 1;
            ++lex_used_count;
            while (lex_next_free < C && lex_used[lex_next_free]) ++lex_next_free;
            ++written;
        }
        return written;
    }

    Tensor forward(const Tensor& input_bits, const Tensor& target_bits,
                   Tensor* core_logits_out = nullptr) {
        auto h = encode_bits(input_bits);
        auto core_logits = bit_head_forward(h, target_bits);
        auto nt = feeder_forward(input_bits, "nt", false);
        auto bt = feeder_forward(input_bits, "bt", true);
        auto fused_in = torch::cat({h.to(torch::kFloat32), nt.to(torch::kFloat32),
                                    bt.to(torch::kFloat32)}, -1);
        fused_in = drop(fused_in);
        auto fh = torch::gelu(lin(fused_in, W.at("fusion_w1"), W.at("fusion_b1")));
        fh = drop(fh);
        fh = torch::gelu(lin(fh, W.at("fusion_w2"), W.at("fusion_b2")));
        auto fusion_logits = lin(fh, W.at("fusion_w3"), W.at("fusion_b3"))
                                 .to(core_logits.dtype());
        auto logits = core_logits + fusion_logits;
        if (cfg.use_lexicon) logits = logits + lex_read(h, target_bits);
        if (core_logits_out) *core_logits_out = core_logits;
        return logits;
    }
};

// ------------------------------- AdamW ---------------------------------------
struct AdamW {
    std::map<string, Tensor> m, v;
    float lr, wd, eps = 1e-8f;
    float module_lr_mult = 1.0f, thought_lr_mult = 1.0f, field_lr_mult = 1.0f;
    int64_t step = 0;
    AdamW(float lr_, float wd_) : lr(lr_), wd(wd_) {}
    double update(std::map<string, Tensor>& W, float clip) {
        ++step;
        torch::NoGradGuard ng;
        Tensor norm2;
        bool have_norm = false;
        for (auto& kv : W) {
            auto& t = kv.second;
            if (!t.requires_grad() || !t.grad().defined()) continue;
            auto g = t.grad();
            auto s = g.pow(2).sum();
            if (!have_norm) { norm2 = s.clone(); have_norm = true; }
            else norm2 = norm2 + s;
        }
        double norm = have_norm ? std::sqrt(norm2.item<double>()) : 0.0;
        float scale = 1.0f;
        if (clip > 0 && norm > clip) scale = (float)(clip / norm);
        float b1 = 0.9f, b2 = 0.999f;
        float bc1 = 1.0f - std::pow(b1, (float)step);
        float bc2 = 1.0f - std::pow(b2, (float)step);
        for (auto& kv : W) {
            const string& n = kv.first;
            auto& t = kv.second;
            if (!t.requires_grad() || !t.grad().defined()) continue;
            auto g = t.grad();
            if (scale != 1.0f) g = g * scale;
            if (!m.count(n)) {
                m[n] = torch::zeros_like(t);
                v[n] = torch::zeros_like(t);
            }
            auto& mt = m[n];
            auto& vt = v[n];
            mt.mul_(b1).add_(g, 1.0f - b1);
            vt.mul_(b2).addcmul_(g, g, 1.0f - b2);
            auto mhat = mt / bc1;
            auto vhat = vt / bc2;
            float lr_n = lr;
            if (n.rfind("fusion.superpos.", 0) == 0 ||
                n.rfind("fusion.deep_expand_concept.", 0) == 0 ||
                n.rfind("fusion.monitor.", 0) == 0)
                lr_n = lr * module_lr_mult;
            else if (n.rfind("fusion.deep_expand_thought.", 0) == 0)
                lr_n = lr * thought_lr_mult;
            else if (n == "definition_lexicon.member_keys")
                lr_n = lr * field_lr_mult;
            t.data().addcdiv_(mhat, vhat.sqrt() + eps, -lr_n);
            if (wd > 0) t.data().mul_(1.0f - lr_n * wd);
        }
        return norm;
    }
    void zero_grad(std::map<string, Tensor>& W) {
        for (auto& kv : W) {
            if (kv.second.requires_grad()) {
                auto g = kv.second.grad();
                if (g.defined()) g.zero_();
            }
        }
    }
    void save_to_map(std::map<string, Tensor>& out) const {
        out["__opt_step"] = torch::tensor({step},
                                          torch::TensorOptions().dtype(torch::kInt64));
        for (auto& kv : m) {
            out["__opt_m/" + kv.first] = kv.second.detach();
            auto it = v.find(kv.first);
            if (it != v.end()) out["__opt_v/" + kv.first] = it->second.detach();
        }
    }
    void load_from_map(const std::map<string, Tensor>& in, torch::Device dev) {
        auto it = in.find("__opt_step");
        if (it != in.end()) step = it->second.item<int64_t>();
        for (auto& kv : in) {
            const string& k = kv.first;
            if (k.rfind("__opt_m/", 0) == 0) {
                string n = k.substr(8);
                m[n] = kv.second.detach().clone().to(dev);
            } else if (k.rfind("__opt_v/", 0) == 0) {
                string n = k.substr(8);
                v[n] = kv.second.detach().clone().to(dev);
            }
        }
    }
};

// ------------------------------ byte helper ----------------------------------
static void raw_to_bit_pair(const vector<uint8_t>& raw, int B, int T,
                            vector<float>& inp, vector<float>& tgt) {
    inp.resize((size_t)B * T * 8);
    tgt.resize((size_t)B * T * 8);
    for (int b = 0; b < B; ++b) {
        const uint8_t* row = raw.data() + (size_t)b * (T + 1);
        for (int t = 0; t < T; ++t) {
            uint8_t a = row[t], c = row[t + 1];
            float* pi = inp.data() + ((size_t)b * T + t) * 8;
            float* pt = tgt.data() + ((size_t)b * T + t) * 8;
            for (int k = 0; k < 8; ++k) {
                pi[k] = BIT_VAL[a][k];
                pt[k] = BIT_VAL[c][k];
            }
        }
    }
}
static Tensor float_vec_tensor(const vector<float>& v, int B, int T,
                               torch::Device dev) {
    auto t = torch::from_blob((void*)v.data(), {B, T, 8},
                              torch::TensorOptions().dtype(torch::kFloat32)).clone();
    return t.to(dev);
}
struct BitBatch { Tensor inp, tgt; };

struct ByteCorpus {
    vector<uint8_t> data;
    int64_t length = 0;
    int64_t excl_lo = 0, excl_hi = 0, holdout = 0;
    bool load(const string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        length = (int64_t)f.tellg(); f.seekg(0);
        data.resize((size_t)length);
        if (length > 0) f.read((char*)data.data(), length);
        return (bool)f;
    }
    void from_bytes(const vector<uint8_t>& b) { data = b; length = (int64_t)b.size(); }
    int64_t max_offset(int T) const {
        int64_t lim = length - holdout - (T + 1);
        return lim;
    }
    bool span_ok(int64_t s, int len) const {
        if (s < 0 || s + len > length - holdout) return false;
        if (excl_hi > excl_lo && !(s + len <= excl_lo || s >= excl_hi)) return false;
        return true;
    }
};

static BitBatch make_corpus_batch(const ByteCorpus& corpus, int B, int T,
                                  torch::Device dev, std::mt19937_64& rng) {
    int64_t maxoff = corpus.max_offset(T);
    if (maxoff < 0) throw std::runtime_error("corpus too short for seq/holdout");
    vector<uint8_t> raw((size_t)B * (T + 1));
    for (int b = 0; b < B; ++b) {
        int64_t s = -1;
        for (int tries = 0; tries < 2000; ++tries) {
            s = (int64_t)(rng() % (uint64_t)(maxoff + 1));
            if (corpus.span_ok(s, T + 1)) break;
            s = -1;
        }
        if (s < 0) throw std::runtime_error("could not sample valid corpus span");
        std::memcpy(raw.data() + (size_t)b * (T + 1),
                    corpus.data.data() + (size_t)s, T + 1);
    }
    vector<float> inp, tgt;
    raw_to_bit_pair(raw, B, T, inp, tgt);
    return {float_vec_tensor(inp, B, T, dev), float_vec_tensor(tgt, B, T, dev)};
}

static BitBatch make_mixed_corpus_batch(const ByteCorpus& a, const ByteCorpus& b,
                                        double frac_a, int B, int T,
                                        torch::Device dev, std::mt19937_64& rng) {
    int64_t max_a = a.max_offset(T), max_b = b.max_offset(T);
    if (max_a < 0 || max_b < 0)
        throw std::runtime_error("corpus too short for mixed seq/holdout");
    vector<uint8_t> raw((size_t)B * (T + 1));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    for (int row = 0; row < B; ++row) {
        bool use_a = u01(rng) < frac_a;
        const ByteCorpus& c = use_a ? a : b;
        int64_t maxoff = use_a ? max_a : max_b;
        int64_t s = -1;
        for (int tries = 0; tries < 2000; ++tries) {
            s = (int64_t)(rng() % (uint64_t)(maxoff + 1));
            if (c.span_ok(s, T + 1)) break;
            s = -1;
        }
        if (s < 0) throw std::runtime_error("could not sample valid mixed span");
        std::memcpy(raw.data() + (size_t)row * (T + 1),
                    c.data.data() + (size_t)s, T + 1);
    }
    vector<float> inp, tgt;
    raw_to_bit_pair(raw, B, T, inp, tgt);
    return {float_vec_tensor(inp, B, T, dev), float_vec_tensor(tgt, B, T, dev)};
}

static BitBatch make_noise_mirror_batch(int B, int T, torch::Device dev,
                                        std::mt19937_64& rng) {
    vector<uint8_t> raw((size_t)B * (T + 1));
    for (int b = 0; b < B; ++b) {
        uint8_t src = (uint8_t)(rng() & 255);
        uint8_t rv = BIT_REV[src];
        uint8_t* row = raw.data() + (size_t)b * (T + 1);
        for (int t = 0; t <= T; ++t) row[t] = (t % 2 == 0) ? src : rv;
    }
    vector<float> inp, tgt;
    raw_to_bit_pair(raw, B, T, inp, tgt);
    return {float_vec_tensor(inp, B, T, dev), float_vec_tensor(tgt, B, T, dev)};
}

// --------------------------- corpus preparation ------------------------------
static bool json_get_string(const string& line, const string& key, string& out) {
    string pat = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = line.find(pat, pos)) != string::npos) {
        size_t i = pos + pat.size();
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= line.size() || line[i] != ':') { pos = i; continue; }
        ++i;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= line.size() || line[i] != '"') return false;
        ++i;
        string s;
        while (i < line.size()) {
            char c = line[i++];
            if (c == '"') { out = std::move(s); return true; }
            if (c != '\\') { s.push_back(c); continue; }
            if (i >= line.size()) break;
            char e = line[i++];
            switch (e) {
                case '"': s.push_back('"'); break;
                case '\\': s.push_back('\\'); break;
                case '/': s.push_back('/'); break;
                case 'b': s.push_back('\b'); break;
                case 'f': s.push_back('\f'); break;
                case 'n': s.push_back('\n'); break;
                case 'r': s.push_back('\r'); break;
                case 't': s.push_back('\t'); break;
                case 'u': {
                    auto hex4 = [&](size_t at, unsigned& val) -> bool {
                        if (at + 4 > line.size()) return false;
                        val = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = line[at + k];
                            val <<= 4;
                            if (h >= '0' && h <= '9') val |= h - '0';
                            else if (h >= 'a' && h <= 'f') val |= h - 'a' + 10;
                            else if (h >= 'A' && h <= 'F') val |= h - 'A' + 10;
                            else return false;
                        }
                        return true;
                    };
                    unsigned cp = 0;
                    if (!hex4(i, cp)) break;
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= line.size() &&
                        line[i] == '\\' && line[i + 1] == 'u') {
                        unsigned lo = 0;
                        if (hex4(i + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                    }
                    if (cp <= 0x7F) s.push_back((char)cp);
                    else if (cp <= 0x7FF) {
                        s.push_back((char)(0xC0 | (cp >> 6)));
                        s.push_back((char)(0x80 | (cp & 0x3F)));
                    } else if (cp <= 0xFFFF) {
                        s.push_back((char)(0xE0 | (cp >> 12)));
                        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        s.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        s.push_back((char)(0xF0 | (cp >> 18)));
                        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        s.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: s.push_back(e); break;
            }
        }
        return false;
    }
    return false;
}
static bool split_in_filter(const string& split, const string& filter) {
    if (filter.empty() || filter == "*") return true;
    string sp = split.empty() ? "train" : split;
    size_t pos = 0;
    while (pos <= filter.size()) {
        size_t c = filter.find(',', pos);
        if (c == string::npos) c = filter.size();
        string tok = filter.substr(pos, c - pos);
        while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(tok.begin());
        if (tok == sp) return true;
        if (c == filter.size()) break;
        pos = c + 1;
    }
    return false;
}
static size_t append_bytes(vector<uint8_t>& out, const string& s) {
    out.insert(out.end(), s.begin(), s.end());
    return out.size();
}
static void load_jsonl_corpus(const string& path, const string& split_filter,
                              bool include_text, vector<uint8_t>& out,
                              int64_t* records_out = nullptr) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open jsonl " + path);
    out.clear();
    string line;
    int64_t records = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        string split;
        if (!json_get_string(line, "split", split)) split = "train";
        if (!split_in_filter(split, split_filter)) continue;
        string rec;
        bool any = false;
        if (include_text) {
            string text;
            if (json_get_string(line, "text", text) && !text.empty()) {
                rec += text; rec += "\n"; any = true;
            }
        }
        string prompt, response, target;
        if (json_get_string(line, "prompt", prompt) && !prompt.empty()) {
            rec += prompt; rec += "\n"; any = true;
        }
        if (json_get_string(line, "response", response) && !response.empty()) {
            rec += response; rec += "\n"; any = true;
        } else if (json_get_string(line, "target", target) && !target.empty()) {
            rec += target; rec += "\n"; any = true;
        }
        if (!any) continue;
        rec += "\n";
        append_bytes(out, rec);
        ++records;
    }
    if (records_out) *records_out = records;
    std::cout << "JSONL_CORPUS path=" << path << " split=" << split_filter
              << " records=" << records << " bytes=" << out.size() << "\n";
}
static bool has_role_marker(const string& s) {
    std::string low; low.reserve(s.size());
    for (char c : s) low.push_back((char)std::tolower((unsigned char)c));
    size_t pos = 0;
    while (pos <= low.size()) {
        size_t e = low.find('\n', pos);
        if (e == string::npos) e = low.size();
        size_t a = pos;
        while (a < e && (low[a] == ' ' || low[a] == '\t' || low[a] == '\r')) ++a;
        for (const char* kw : {"user:", "assistant:", "human:", "system:", "ai:"}) {
            size_t kl = std::strlen(kw);
            if (e - a >= kl && low.compare(a, kl, kw) == 0) return true;
        }
        if (low.find("<|user|>", pos) != string::npos ||
            low.find("<|assistant|>", pos) != string::npos ||
            low.find("<|system|>", pos) != string::npos ||
            low.find("[inst]", pos) != string::npos ||
            low.find("### instruction", pos) != string::npos ||
            low.find("### response", pos) != string::npos) return true;
        if (e == low.size()) break;
        pos = e + 1;
    }
    return false;
}
static void prepare_wordnet_dir(const string& dir, const string& out_train,
                                const string& out_val, int val_lines, int seed) {
    vector<string> defs;
    std::unordered_set<string> seen;
    int rejected_short = 0, rejected_role = 0, rejected_dup = 0;
    for (const char* fn : {"data.noun", "data.verb", "data.adj", "data.adv"}) {
        string path = dir + "/" + fn;
        std::ifstream f(path);
        if (!f) { std::cout << "WORDNET_MISSING " << path << "\n"; continue; }
        string line;
        while (std::getline(f, line)) {
            if (line.size() >= 2 && line[0] == ' ' && line[1] == ' ') continue;
            auto bar = line.find(" | ");
            if (bar == string::npos) continue;
            string left = line.substr(0, bar);
            string gloss = line.substr(bar + 3);
            std::istringstream ls(left);
            vector<string> toks; string w;
            while (ls >> w) toks.push_back(w);
            if (toks.size() < 5) continue;
            unsigned long wcnt = 0;
            try { wcnt = std::stoul(toks[3], nullptr, 16); }
            catch (...) { continue; }
            vector<string> words;
            for (unsigned long i = 0; i < wcnt; ++i) {
                size_t idx = 4 + 2 * i;
                if (idx >= toks.size()) break;
                string ww = toks[idx];
                for (char& c : ww) if (c == '_') c = ' ';
                words.push_back(ww);
            }
            if (words.empty()) continue;
            string g;
            bool sp = false;
            for (char c : gloss) {
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { sp = !g.empty(); continue; }
                if (sp) { g.push_back(' '); sp = false; }
                g.push_back(c);
            }
            while (!g.empty() && g.back() == ' ') g.pop_back();
            if (g.size() < 12) { rejected_short++; continue; }
            string txt;
            for (size_t i = 0; i < words.size(); ++i) {
                if (i) txt += ", ";
                txt += words[i];
            }
            txt += ": " + g + "\n";
            if (txt.size() < 24) { rejected_short++; continue; }
            if (has_role_marker(txt)) { rejected_role++; continue; }
            if (!seen.insert(txt).second) { rejected_dup++; continue; }
            defs.push_back(txt);
        }
    }
    std::mt19937 rng((uint32_t)seed);
    std::shuffle(defs.begin(), defs.end(), rng);
    int n_val = std::min<int>(std::max(0, val_lines), std::max<int>(0, (int)defs.size() - 1));
    vector<uint8_t> tr, va;
    for (int i = 0; i < (int)defs.size(); ++i) {
        if (i < n_val) append_bytes(va, defs[i]);
        else append_bytes(tr, defs[i]);
    }
    {
        std::ofstream f(out_train, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + out_train);
        f.write((const char*)tr.data(), (std::streamsize)tr.size());
    }
    if (!out_val.empty()) {
        std::ofstream f(out_val, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + out_val);
        f.write((const char*)va.data(), (std::streamsize)va.size());
    }
    std::cout << "WORDNET_CORPUS docs=" << defs.size() << " train_bytes=" << tr.size()
              << " val_bytes=" << va.size() << " val_docs=" << n_val
              << " rejected_short=" << rejected_short
              << " rejected_role=" << rejected_role
              << " rejected_dup=" << rejected_dup << "\n";
}

// ------------------------------- evaluate ------------------------------------
struct AutoCast {
    bool prev = false;
    bool armed = false;
    AutoCast(bool enable, at::ScalarType dtype = at::kBFloat16) {
        if (enable) {
            prev = at::autocast::is_autocast_enabled(at::kCUDA);
            at::autocast::set_autocast_enabled(at::kCUDA, true);
            at::autocast::set_autocast_dtype(at::kCUDA, dtype);
            armed = true;
        }
    }
    ~AutoCast() {
        if (armed) {
            at::autocast::set_autocast_enabled(at::kCUDA, prev);
            if (!prev) at::autocast::set_autocast_enabled(at::kCUDA, false);
        }
    }
};

static double bits_loss_cpu(const vector<float>& z, const vector<float>& y) {
    double sum = 0.0;
    for (size_t i = 0; i < z.size(); ++i) {
        double zz = std::max(-30.0, std::min(30.0, (double)z[i]));
        double p = 1.0 / (1.0 + std::exp(-zz));
        p = std::max(1e-12, std::min(1.0 - 1e-12, p));
        double t = y[i] > 0.5f ? 1.0 : 0.0;
        sum += -(t * std::log2(p) + (1.0 - t) * std::log2(1.0 - p));
    }
    return sum;
}
static double bpb_from_logits_cpu(const vector<float>& z, const vector<float>& y) {
    if (z.empty() || z.size() != y.size()) return 0.0;
    double bits = bits_loss_cpu(z, y);
    size_t bytes = z.size() / 8;
    return bytes ? bits / (double)bytes : 0.0;
}

static double eval_corpus_bpb(BitFirstModel& model, const ByteCorpus& corpus,
                              int n_segments, int seg_len, torch::Device dev,
                              bool use_amp, bool online_ngram = false,
                              double* ngram_out = nullptr,
                              double* bayes_out = nullptr,
                              bool online_mix = false,
                              double* mix_out = nullptr) {
    if (corpus.length < 2) return 0.0;
    int L = std::min<int>(seg_len, (int)corpus.length - 1);
    if (L <= 0) return 0.0;
    int max_start = (int)corpus.length - 1 - L;
    int nseg = std::max(1, std::min(n_segments, max_start + 1));
    vector<int> starts(nseg);
    for (int i = 0; i < nseg; ++i) {
        if (max_start <= 0) starts[i] = 0;
        else starts[i] = (int)((int64_t)max_start * i / std::max(1, nseg - 1));
    }
    int eb = std::min(nseg, 8);
    double nats_sum = 0.0;
    double ngram_bits_sum = 0.0, bayes_bits_sum = 0.0, mix_bits_sum = 0.0;
    double seg_bytes_sum = 0.0;
    vector<uint8_t> raw((size_t)eb * (L + 1));
    vector<int> orders = {2, 4, 6, 8, 12, 16};
    vector<double> alphas = {1.0};
    vector<float> ng_bits;
    bool need_ng = online_ngram || online_mix;
    for (int lo = 0; lo < nseg; lo += eb) {
        int cnt = std::min(eb, nseg - lo);
        for (int i = 0; i < cnt; ++i) {
            memcpy(raw.data() + (size_t)i * (L + 1),
                   corpus.data.data() + starts[lo + i], L + 1);
        }
        vector<float> inp_v, tgt_v;
        raw_to_bit_pair(raw, cnt, L, inp_v, tgt_v);
        auto inp = float_vec_tensor(inp_v, cnt, L, dev);
        auto tgt = float_vec_tensor(tgt_v, cnt, L, dev);
        Tensor logits;
        {
            torch::NoGradGuard ng;
            AutoCast ac(use_amp);
            bool prev_training = model.training;
            model.training = false;
            logits = model.forward(inp, tgt);
            model.training = prev_training;
        }
        auto lf = logits.to(torch::kFloat32);
        auto bce = torch::binary_cross_entropy_with_logits(lf, tgt);
        nats_sum += bce.item<double>() * (double)lf.numel();
        seg_bytes_sum += (double)cnt * L;
        if (need_ng) {
            auto lc = lf.to(torch::kCPU, torch::kFloat32).contiguous();
            const float* lp = lc.data_ptr<float>();
            int N = L * 8;
            vector<float> y(N), model_z(N), ng_z(N), mix_z(N), z2(2 * N);
            vector<float> X(N * 11);
            for (int i = 0; i < cnt; ++i) {
                const uint8_t* seq = raw.data() + (size_t)i * (L + 1);
                adaptive_ngram_bits(seq, L + 1, orders, alphas, ng_bits);
                const float* ngp = ng_bits.data(); // channel 0
                for (int t = 0; t < L; ++t) {
                    const float* tgt_row = tgt_v.data() + ((size_t)i * L + t) * 8;
                    for (int b = 0; b < 8; ++b) {
                        int j = t * 8 + b;
                        y[j] = tgt_row[b];
                        model_z[j] = lp[(size_t)i * N + j];
                        ng_z[j] = ngp[((size_t)(t + 1) * 8) + b];
                    }
                }
                if (online_ngram) {
                    ngram_bits_sum += bits_loss_cpu(ng_z, y);
                    std::copy(model_z.begin(), model_z.end(), z2.begin());
                    std::copy(ng_z.begin(), ng_z.end(), z2.begin() + N);
                    bayes_mix_cpu(z2.data(), 2, N, y.data(), 0.25f, 0.999f,
                                  nullptr, mix_z.data());
                    bayes_bits_sum += bits_loss_cpu(mix_z, y);
                }
                if (online_mix) {
                    for (int j = 0; j < N; ++j) {
                        float* x = X.data() + (size_t)j * 11;
                        x[0] = 1.0f;
                        x[1] = ng_z[j];
                        x[2 + (j % 8)] = 1.0f;
                    }
                    vector<float> outz(N);
                    online_mix_cpu(X.data(), N, 11, y.data(), model_z.data(),
                                   0.02f, 0.01f, nullptr, outz.data());
                    mix_bits_sum += bits_loss_cpu(outz, y);
                }
            }
        }
    }
    if (ngram_out) *ngram_out = seg_bytes_sum > 0 ? ngram_bits_sum / seg_bytes_sum : 0.0;
    if (bayes_out) *bayes_out = seg_bytes_sum > 0 ? bayes_bits_sum / seg_bytes_sum : 0.0;
    if (mix_out) *mix_out = seg_bytes_sum > 0 ? mix_bits_sum / seg_bytes_sum : 0.0;
    return seg_bytes_sum > 0 ? nats_sum / (seg_bytes_sum * std::log(2.0)) : 0.0;
}

// ------------------------------ train helpers --------------------------------
static double lr_schedule(int step, int total, int warmup, float base_lr,
                          float min_lr) {
    if (step < warmup)
        return (double)base_lr * (double)(step + 1) / (double)std::max(1, warmup);
    double denom = (double)std::max(1, total - warmup);
    double prog = std::min(1.0, (double)(step - warmup) / denom);
    return min_lr + (base_lr - min_lr) * 0.5 *
                        (1.0 + std::cos(3.14159265358979323846 * prog));
}

static bool train_one_step(BitFirstModel& model, AdamW& opt, const BitBatch& b,
                           const Cfg& cfg, bool use_amp, double& loss_bpb,
                           double* bit_acc = nullptr, double* exact_acc = nullptr,
                           double* grad_norm = nullptr) {
    Tensor logits, core_logits;
    {
        AutoCast ac(use_amp);
        bool prev_training = model.training;
        model.training = true;
        logits = model.forward(b.inp, b.tgt, &core_logits);
        model.training = prev_training;
    }
    auto lf = logits.to(torch::kFloat32);
    auto bce = torch::binary_cross_entropy_with_logits(lf, b.tgt);
    Tensor loss = bce;
    if (cfg.aux_core_weight != 0.0f) {
        auto cf = core_logits.to(torch::kFloat32);
        loss = loss + cfg.aux_core_weight *
                          torch::binary_cross_entropy_with_logits(cf, b.tgt);
    }
    if (!torch::isfinite(loss).all().item<bool>()) {
        opt.zero_grad(model.W);
        return false;
    }
    loss_bpb = bce.item<double>() * 8.0 / std::log(2.0);
    if (bit_acc || exact_acc) {
        auto pred = (lf.detach() > 0).to(torch::kFloat32);
        auto eq = pred.eq(b.tgt.to(torch::kFloat32));
        if (bit_acc) *bit_acc = eq.to(torch::kFloat32).mean().item<double>();
        if (exact_acc) {
            auto bl = eq.reshape({b.inp.size(0), b.inp.size(1), 8}).all(-1)
                          .to(torch::kFloat32);
            *exact_acc = bl.mean().item<double>();
        }
    }
    opt.zero_grad(model.W);
    loss.backward();
    double gn = opt.update(model.W, cfg.grad_clip);
    if (grad_norm) *grad_norm = gn;
    return true;
}

static void save_checkpoint_file(const string& path, const BitFirstModel& model,
                                 const AdamW* opt, const Meta& meta) {
    if (path.empty()) return;
    std::map<string, Tensor> snap = model.W;
    snap["__cfg"] = torch::tensor(model.cfg.to_i64(),
                                  torch::TensorOptions().dtype(torch::kInt64));
    snap["__meta"] = torch::tensor(meta.to_i64(),
                                   torch::TensorOptions().dtype(torch::kInt64));
    if (opt) opt->save_to_map(snap);
    write_raw_file(path, snap);
}

static void apply_loaded_weights(const std::map<string, Tensor>& loaded,
                                 BitFirstModel& model, torch::Device dev) {
    for (auto& kv : model.W) {
        auto it = loaded.find(kv.first);
        if (it == loaded.end())
            throw std::runtime_error("checkpoint missing weight " + kv.first);
        bool req = is_trainable(kv.first);
        kv.second = it->second.detach().clone().to(dev);
        kv.second.set_requires_grad(req);
    }
    model.lex_rebuild_state();
}

static std::map<string, Tensor> clone_model_weights(const BitFirstModel& model) {
    std::map<string, Tensor> snap;
    for (auto& kv : model.W) snap[kv.first] = kv.second.detach().clone();
    return snap;
}
static void restore_model_weights(BitFirstModel& model,
                                  const std::map<string, Tensor>& snap) {
    torch::NoGradGuard ng;
    for (auto& kv : model.W) {
        auto it = snap.find(kv.first);
        if (it == snap.end()) continue;
        kv.second.data().copy_(it->second);
    }
    model.lex_rebuild_state();
}

static std::pair<int64_t, int64_t> model_param_counts(const BitFirstModel& model) {
    int64_t total = 0, trainable = 0;
    for (auto& kv : model.W) {
        const string& n = kv.first;
        if (n.rfind("__", 0) == 0) continue;
        if (n == "lex_member_targets" || n == "lex_member_valid" ||
            n == "lex_concept_used") continue;
        total += kv.second.numel();
        if (kv.second.requires_grad()) trainable += kv.second.numel();
    }
    return {total, trainable};
}

static void write_bytes_file(const string& path, const vector<uint8_t>& b) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    if (!b.empty()) f.write((const char*)b.data(), (std::streamsize)b.size());
}

// -------------------------------- selftest -----------------------------------
static int selftest(torch::Device dev, bool use_cuda_build) {
    std::cout << "BITFIRST_SELFTEST device=" << dev << " cuda_build="
              << (use_cuda_build ? "1" : "0") << "\n";
    Cfg cfg;
    cfg.d_model = 32; cfg.core_layers = 2; cfg.core_heads = 2; cfg.head_dim = 8;
    cfg.mlp_hidden = 64; cfg.conv_kernel = 3; cfg.chunk = 8; cfg.head_hid = 32;
    cfg.feeder_dim = 16; cfg.feeder_layers = 1; cfg.feeder_kernel = 3;
    cfg.feeder_mlp_hidden = 32; cfg.fusion_hid = 32;
    cfg.lex_concepts = 8; cfg.lex_members = 4; cfg.lex_key_dim = 8;
    cfg.lex_top_concepts = 4; cfg.lex_top_members = 2; cfg.lex_chunk = 4;
    cfg.use_lexicon = true; cfg.batch = 2; cfg.seq = 12; cfg.lr = 3e-3f;
    cfg.amp = false; cfg.validate();
    BitFirstModel model(cfg, dev);
    model.lex_rebuild_state();

    // 1. bit tables and byte -> MSB-first bits
    if (BIT_REV[1] != 128 || BIT_REV[128] != 1 || BIT_VAL[1][7] != 1.0f ||
        BIT_VAL[128][0] != 1.0f || BIT_VAL[255][0] != 1.0f) {
        std::cerr << "bit table failed\n"; return 1;
    }
    vector<uint8_t> raw5 = {0, 1, 127, 128, 255};
    vector<float> iv, tv;
    raw_to_bit_pair(raw5, 1, 4, iv, tv);
    if (iv.size() != 32 || iv[(0 * 4 + 1) * 8 + 7] != 1.0f ||
        iv[(0 * 4 + 3) * 8 + 0] != 1.0f || tv[(0 * 4 + 3) * 8 + 0] != 1.0f) {
        std::cerr << "bit conversion failed\n"; return 1;
    }
    auto inp = float_vec_tensor(iv, 1, 4, dev);
    auto tgt = float_vec_tensor(tv, 1, 4, dev);
    std::cout << "SELFTEST_BITS_OK\n";

    // 2. causal forward and conditional bit prefix causality
    auto input2 = inp.clone();
    input2.select(1, 3).fill_(0.0f);
    auto l1 = model.forward(inp, tgt);
    auto l2 = model.forward(input2, tgt);
    auto diff_prefix = (l1.slice(1, 0, 3) - l2.slice(1, 0, 3)).abs().max().item<float>();
    auto diff_last = (l1.slice(1, 3, 4) - l2.slice(1, 3, 4)).abs().max().item<float>();
    if (diff_prefix != 0.0f || diff_last <= 0.0f) {
        std::cerr << "strict causality failed prefix=" << diff_prefix
                  << " last=" << diff_last << "\n"; return 1;
    }
    auto tgt3 = tgt.clone();
    float cur_bit = tgt3.index({0, 2, 4}).item<float>();
    tgt3.index_put_({0, 2, 4}, torch::tensor(1.0f - cur_bit,
                      torch::TensorOptions().dtype(torch::kFloat32).device(dev)));
    auto l3 = model.forward(inp, tgt3);
    auto bit_prefix_zero = (l1.select(1, 2).slice(1, 0, 5) -
                            l3.select(1, 2).slice(1, 0, 5)).abs().max().item<float>();
    auto bit_after_nonzero = (l1.select(1, 2).slice(1, 5, 8) -
                              l3.select(1, 2).slice(1, 5, 8)).abs().max().item<float>();
    if (bit_prefix_zero != 0.0f || bit_after_nonzero <= 0.0f) {
        std::cerr << "conditional bit prefix failed prefix=" << bit_prefix_zero
                  << " after=" << bit_after_nonzero << "\n"; return 1;
    }
    std::cout << "SELFTEST_CAUSAL_OK last_delta=" << diff_last
              << " bit_delta=" << bit_after_nonzero << "\n";

    // 3. lexicon active write + hierarchical read
    auto opts = model.W.at("bitenc1_w").options();
    auto hcore = torch::randn({1, 16, cfg.d_model}, opts);
    vector<int64_t> tgbytes(16);
    for (int i = 0; i < 16; ++i) tgbytes[i] = (i * 17 + 3) % 256;
    auto ty = torch::from_blob(tgbytes.data(), {16},
                               torch::TensorOptions().dtype(torch::kInt64)).clone().to(dev);
    int chunks = model.lex_write_full_definition(hcore, ty);
    if (chunks <= 0 || model.lex_used_count <= 0) {
        std::cerr << "lexicon write failed\n"; return 1;
    }
    model.W.at("lex_read_gate").data().fill_(0.05f);
    auto ltgt = torch::randint(0, 2, {1, 16, 8},
                               opts.dtype(torch::kFloat32));
    auto lex_res = model.lex_read(hcore, ltgt);
    auto lex_abs = lex_res.abs().max().item<float>();
    if (!torch::isfinite(lex_res).all().item<bool>() || lex_abs <= 0.0f) {
        std::cerr << "lexicon read failed abs=" << lex_abs << "\n"; return 1;
    }
    std::cout << "SELFTEST_LEXICON_OK chunks=" << chunks
              << " used=" << model.lex_used_count << " max_abs=" << lex_abs << "\n";

    // 4. from-noise mirroring batch shape/pattern
    std::mt19937_64 rng(7);
    auto nb = make_noise_mirror_batch(2, 12, dev, rng);
    auto nbcpu_in = nb.inp.to(torch::kCPU, torch::kFloat32).contiguous();
    auto nbcpu_tg = nb.tgt.to(torch::kCPU, torch::kFloat32).contiguous();
    const float* ip = nbcpu_in.data_ptr<float>();
    const float* tp = nbcpu_tg.data_ptr<float>();
    for (int b = 0; b < 2; ++b) {
        vector<int> row(13, 0);
        for (int t = 0; t < 12; ++t)
            for (int k = 0; k < 8; ++k)
                if (ip[((size_t)b * 12 + t) * 8 + k] > 0.5f) row[t] |= 1 << (7 - k);
        for (int k = 0; k < 8; ++k)
            if (tp[((size_t)b * 12 + 11) * 8 + k] > 0.5f) row[12] |= 1 << (7 - k);
        for (int t = 0; t < 13; ++t) {
            int want = (t % 2 == 0) ? row[0] : (int)BIT_REV[row[0]];
            if (row[t] != want) { std::cerr << "noise mirror pattern failed\n"; return 1; }
        }
    }
    std::cout << "SELFTEST_NOISE_OK\n";

    // 5. salvaged causal online kernels
    vector<uint8_t> oseq(64);
    for (int i = 0; i < 64; ++i) oseq[i] = (uint8_t)('a' + (i % 5));
    vector<int> oo = {2, 4};
    vector<double> oa = {1.0};
    vector<float> obits;
    adaptive_ngram_bits(oseq.data(), (int)oseq.size(), oo, oa, obits);
    if (obits.size() != (size_t)oseq.size() * 8) {
        std::cerr << "online ngram shape failed\n"; return 1;
    }
    vector<float> uniform(256, 1.0f / 256.0f), bl(8);
    byte_dist_to_bit_logits_cpu(uniform.data(), 42, bl.data());
    for (float v : bl) if (std::fabs(v) > 1e-6f) {
        std::cerr << "byte_dist_to_bit_logits failed\n"; return 1;
    }
    vector<float> z2(32), outmix(16), ymix(16);
    for (int i = 0; i < 32; ++i) z2[i] = (i % 2 ? 0.3f : -0.2f);
    for (int i = 0; i < 16; ++i) ymix[i] = (float)(i % 2);
    bayes_mix_cpu(z2.data(), 2, 16, ymix.data(), 0.25f, 0.999f, nullptr, outmix.data());
    for (float v : outmix) if (!std::isfinite(v)) {
        std::cerr << "bayes_mix nonfinite\n"; return 1;
    }
    std::cout << "SELFTEST_ONLINE_OK\n";

    // 6. backward + AdamW step on a raw byte batch
    ByteCorpus synth;
    vector<uint8_t> sdata(2048);
    for (int i = 0; i < 2048; ++i) sdata[i] = (uint8_t)((i * 37 + 11) % 251);
    synth.from_bytes(sdata);
    auto batch = make_corpus_batch(synth, cfg.batch, cfg.seq, dev, rng);
    AdamW opt(cfg.lr, cfg.weight_decay);
    auto before = model.W.at("bitenc1_w").detach().clone();
    double loss_bpb = 0.0, bit_acc = 0.0, exact_acc = 0.0, gn = 0.0;
    bool ok = train_one_step(model, opt, batch, cfg, false, loss_bpb,
                             &bit_acc, &exact_acc, &gn);
    auto delta = (model.W.at("bitenc1_w").detach() - before).abs().max().item<float>();
    if (!ok || !std::isfinite(loss_bpb) || delta <= 0.0f) {
        std::cerr << "train step failed ok=" << ok << " loss=" << loss_bpb
                  << " delta=" << delta << "\n"; return 1;
    }
    std::cout << "SELFTEST_TRAIN_OK loss_bpb=" << loss_bpb
              << " delta=" << delta << " grad_norm=" << gn << "\n";

    // 7. raw checkpoint + optimizer/meta roundtrip
    const char* tmpdir = std::getenv("TMPDIR");
    string tmp_path = string(tmpdir && *tmpdir ? tmpdir : ".") +
                      "/bitfirst_unified_selftest.raw";
    Meta meta;
    meta.global_step = 7; meta.stage = 1; meta.stage_step = 3;
    meta.best_self_bpb = 2.5; meta.stage1_bit_acc = 0.99f;
    save_checkpoint_file(tmp_path, model, &opt, meta);
    Cfg cfg2;
    std::map<string, Tensor> loaded;
    read_raw_file(tmp_path, loaded, cfg2);
    Meta meta2;
    if (loaded.count("__meta")) meta2.from_i64(loaded.at("__meta"));
    BitFirstModel model2(cfg2, dev);
    apply_loaded_weights(loaded, model2, dev);
    AdamW opt2(cfg2.lr, cfg2.weight_decay);
    opt2.load_from_map(loaded, dev);
    if (opt2.step != opt.step || meta2.global_step != 7 || meta2.stage != 1) {
        std::cerr << "checkpoint metadata failed\n"; return 1;
    }
    torch::NoGradGuard ng;
    auto o1 = model.forward(batch.inp, batch.tgt);
    auto o2 = model2.forward(batch.inp, batch.tgt);
    auto rd = (o1 - o2).abs().max().item<float>();
    if (!std::isfinite(rd) || rd > 1e-4f) {
        std::cerr << "checkpoint roundtrip failed rd=" << rd << "\n"; return 1;
    }
    std::remove(tmp_path.c_str());
    std::cout << "SELFTEST_CHECKPOINT_OK max_diff=" << rd << "\n";
    std::cout << "BITFIRST_SELFTEST_OK\n";
    return 0;
}

// ============================================================================
// v74 compatibility adapter: exact native C++ port of the promoted
// BitFirstUnifiedLM (sscf-bitfirst-unified-v5), direct .pt checkpoint loading
// through LibTorch's archive reader, cached retrieval-input eval and the v74
// Bayesian/online-residual postprocess.
// ============================================================================
extern "C" {
typedef unsigned char bfc_z_byte;
typedef unsigned int bfc_z_uint;
typedef unsigned long bfc_z_ulong;
typedef void* bfc_z_voidpf;
typedef struct bfc_z_stream_s {
    bfc_z_byte* next_in; bfc_z_uint avail_in; bfc_z_ulong total_in;
    bfc_z_byte* next_out; bfc_z_uint avail_out; bfc_z_ulong total_out;
    const char* msg; void* state;
    bfc_z_voidpf (*zalloc)(bfc_z_voidpf, bfc_z_uint, bfc_z_uint);
    void (*zfree)(bfc_z_voidpf, bfc_z_voidpf); bfc_z_voidpf opaque;
    int data_type; bfc_z_ulong adler; bfc_z_ulong reserved;
} bfc_z_stream;
int inflateInit2_(bfc_z_stream*, int, const char*, int);
int inflate(bfc_z_stream*, int);
int inflateEnd(bfc_z_stream*);
}
namespace v74 {

using c10::IValue;

static uint16_t rd16(const vector<uint8_t>& b, size_t o) {
    return (uint16_t)b[o] | ((uint16_t)b[o + 1] << 8);
}
static uint32_t rd32(const vector<uint8_t>& b, size_t o) {
    return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) |
           ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24);
}
struct ZipEntry { string name; uint16_t method = 0; uint32_t csize = 0, usize = 0, loff = 0; };
static vector<ZipEntry> list_zip(const string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open zip " + path);
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    vector<uint8_t> b(sz);
    if (sz) f.read((char*)b.data(), (std::streamsize)sz);
    if (b.size() < 22) throw std::runtime_error("zip too small");
    size_t eocd = SIZE_MAX;
    size_t start = b.size() >= 22 ? b.size() - 22 : 0;
    for (size_t i = start; ; --i) {
        if (rd32(b, i) == 0x06054b50u) { eocd = i; break; }
        if (i == 0) break;
    }
    if (eocd == SIZE_MAX) throw std::runtime_error("zip EOCD not found");
    uint16_t count = rd16(b, eocd + 10);
    uint32_t cd_off = rd32(b, eocd + 16);
    vector<ZipEntry> out;
    size_t p = cd_off;
    for (uint16_t i = 0; i < count; ++i) {
        if (p + 46 > b.size() || rd32(b, p) != 0x02014b50u)
            throw std::runtime_error("bad zip central directory");
        ZipEntry e;
        e.method = rd16(b, p + 10);
        e.csize = rd32(b, p + 20);
        e.usize = rd32(b, p + 24);
        uint16_t nlen = rd16(b, p + 28), elen = rd16(b, p + 30), clen = rd16(b, p + 32);
        e.loff = rd32(b, p + 42);
        e.name.assign((const char*)b.data() + p + 46, nlen);
        out.push_back(e);
        p += 46 + nlen + elen + clen;
    }
    return out;
}
static vector<uint8_t> read_zip_entry(const string& path, const ZipEntry& e) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open zip " + path);
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    vector<uint8_t> b(sz);
    if (sz) f.read((char*)b.data(), (std::streamsize)sz);
    size_t l = e.loff;
    if (l + 30 > b.size() || rd32(b, l) != 0x04034b50u)
        throw std::runtime_error("bad zip local header");
    uint16_t nlen = rd16(b, l + 26), elen = rd16(b, l + 28);
    size_t off = l + 30 + nlen + elen;
    if (off + e.csize > b.size()) throw std::runtime_error("zip entry truncated");
    vector<uint8_t> out(e.usize);
    if (e.method == 0) {
        if (e.csize != e.usize) throw std::runtime_error("zip store size mismatch");
        std::memcpy(out.data(), b.data() + off, e.csize);
    } else if (e.method == 8) {
        if (e.usize == 0) return out;
        bfc_z_stream zs{};
        zs.next_in = (bfc_z_byte*)(b.data() + off);
        zs.avail_in = e.csize;
        zs.next_out = (bfc_z_byte*)out.data();
        zs.avail_out = e.usize;
        int rc = inflateInit2_(&zs, -15, "1.2.11", (int)sizeof(bfc_z_stream));
        if (rc != 0) throw std::runtime_error("zlib inflateInit failed");
        rc = inflate(&zs, 0);
        while (rc == 0 && zs.avail_out > 0) rc = inflate(&zs, 0);
        inflateEnd(&zs);
        if (rc != 1 || zs.total_out != e.usize)
            throw std::runtime_error("zlib inflate failed");
    } else {
        throw std::runtime_error("unsupported zip compression method");
    }
    return out;
}
struct NpyData { vector<int64_t> shape; string descr; vector<uint8_t> data; };
static NpyData parse_npy(const vector<uint8_t>& raw) {
    if (raw.size() < 10 || raw[0] != 0x93 || raw[1] != 'N' || raw[2] != 'U' ||
        raw[3] != 'M' || raw[4] != 'P' || raw[5] != 'Y')
        throw std::runtime_error("bad npy magic");
    int major = raw[6];
    size_t hlen = 0, hstart = 10;
    if (major == 1) { hlen = rd16(raw, 8); hstart = 10; }
    else if (major == 2 || major == 3) { hlen = rd32(raw, 8); hstart = 12; }
    else throw std::runtime_error("unsupported npy version");
    if (hstart + hlen > raw.size()) throw std::runtime_error("npy header truncated");
    string header((const char*)raw.data() + hstart, hlen);
    auto dpos = header.find("'descr'");
    if (dpos == string::npos) throw std::runtime_error("npy descr missing");
    auto colon = header.find(':', dpos);
    auto q1 = header.find('\'', colon + 1);
    auto q2 = header.find('\'', q1 + 1);
    if (q1 == string::npos || q2 == string::npos) throw std::runtime_error("npy descr bad");
    NpyData out;
    out.descr = header.substr(q1 + 1, q2 - q1 - 1);
    if (header.find("'fortran_order': True") != string::npos)
        throw std::runtime_error("fortran npy unsupported");
    auto spos = header.find("'shape'");
    auto lp = header.find('(', spos);
    auto rp = header.find(')', lp);
    if (lp == string::npos || rp == string::npos) throw std::runtime_error("npy shape bad");
    string sh = header.substr(lp + 1, rp - lp - 1);
    for (char& c : sh) if (c == ',') c = ' ';
    std::istringstream iss(sh);
    int64_t d = 0;
    while (iss >> d) out.shape.push_back(d);
    size_t data_off = hstart + hlen;
    out.data.assign(raw.begin() + data_off, raw.end());
    return out;
}
static Tensor npz_load_tensor(const string& npz_path, const string& key, torch::Device dev) {
    auto entries = list_zip(npz_path);
    string want = key + ".npy";
    for (auto& e : entries) {
        if (e.name == want) {
            auto raw = read_zip_entry(npz_path, e);
            auto arr = parse_npy(raw);
            auto opts = torch::TensorOptions().dtype(torch::kFloat32);
            int64_t numel = 1;
            for (auto d : arr.shape) numel *= d;
            size_t need = 0;
            if (arr.descr.find("f4") != string::npos) {
                need = (size_t)numel * 4;
                if (arr.data.size() < need) throw std::runtime_error("npy f4 size");
                auto t = torch::from_blob(arr.data.data(), arr.shape, opts).clone();
                return t.to(dev, torch::kFloat32);
            } else if (arr.descr.find("f8") != string::npos) {
                need = (size_t)numel * 8;
                if (arr.data.size() < need) throw std::runtime_error("npy f8 size");
                auto t = torch::from_blob(arr.data.data(), arr.shape,
                                          opts.dtype(torch::kFloat64)).clone();
                return t.to(dev, torch::kFloat32);
            } else if (arr.descr.find("u1") != string::npos || arr.descr.find("|b1") != string::npos) {
                need = (size_t)numel;
                if (arr.data.size() < need) throw std::runtime_error("npy u1 size");
                auto t = torch::from_blob(arr.data.data(), arr.shape,
                                          opts.dtype(torch::kUInt8)).clone();
                return t.to(dev, torch::kUInt8);
            } else if (arr.descr.find("i4") != string::npos) {
                need = (size_t)numel * 4;
                if (arr.data.size() < need) throw std::runtime_error("npy i4 size");
                auto t = torch::from_blob(arr.data.data(), arr.shape,
                                          opts.dtype(torch::kInt32)).clone();
                return t.to(dev, torch::kInt32);
            } else if (arr.descr.find("i8") != string::npos) {
                need = (size_t)numel * 8;
                if (arr.data.size() < need) throw std::runtime_error("npy i8 size");
                auto t = torch::from_blob(arr.data.data(), arr.shape,
                                          opts.dtype(torch::kInt64)).clone();
                return t.to(dev, torch::kInt64);
            }
            throw std::runtime_error("unsupported npy dtype " + arr.descr);
        }
    }
    throw std::runtime_error("npz key not found: " + key);
}

static bool idict_has(const IValue& d, const string& key) {
    if (!d.isGenericDict()) return false;
    for (const auto& kv : d.toGenericDict()) {
        if (kv.key().isString() && string(kv.key().toStringRef()) == key) return true;
    }
    return false;
}
static IValue idict_get(const IValue& d, const string& key, bool required = true) {
    if (d.isGenericDict()) {
        for (const auto& kv : d.toGenericDict()) {
            if (kv.key().isString() && string(kv.key().toStringRef()) == key)
                return kv.value();
        }
    }
    if (required) throw std::runtime_error("missing checkpoint key: " + key);
    return IValue();
}
static int64_t ival_int(const IValue& v) {
    if (v.isInt()) return v.toInt();
    if (v.isDouble()) return (int64_t)std::llround(v.toDouble());
    if (v.isBool()) return v.toBool() ? 1 : 0;
    throw std::runtime_error("expected numeric checkpoint value");
}
static double ival_double(const IValue& v) {
    if (v.isDouble()) return v.toDouble();
    if (v.isInt()) return (double)v.toInt();
    if (v.isBool()) return v.toBool() ? 1.0 : 0.0;
    throw std::runtime_error("expected numeric checkpoint value");
}
static bool ival_bool(const IValue& v) {
    if (v.isBool()) return v.toBool();
    if (v.isInt()) return v.toInt() != 0;
    if (v.isDouble()) return v.toDouble() != 0.0;
    throw std::runtime_error("expected bool checkpoint value");
}
static string ival_str(const IValue& v) {
    if (v.isString()) return string(v.toStringRef());
    throw std::runtime_error("expected string checkpoint value");
}
static vector<int64_t> ival_int_list(const IValue& v) {
    vector<int64_t> out;
    if (v.isList()) {
        for (const auto& e : v.toList()) out.push_back(ival_int(e));
        return out;
    }
    if (v.isTuple()) {
        for (const auto& e : v.toTuple()->elements()) out.push_back(ival_int(e));
        return out;
    }
    throw std::runtime_error("expected list/tuple checkpoint value");
}
static vector<float> ival_float_list(const IValue& v) {
    vector<float> out;
    if (v.isList()) {
        for (const auto& e : v.toList()) out.push_back((float)ival_double(e));
        return out;
    }
    if (v.isTuple()) {
        for (const auto& e : v.toTuple()->elements()) out.push_back((float)ival_double(e));
        return out;
    }
    throw std::runtime_error("expected float list/tuple checkpoint value");
}
static int64_t cfg_i(const IValue& d, const string& k, int64_t def) {
    if (!idict_has(d, k)) return def;
    return ival_int(idict_get(d, k));
}
static double cfg_f(const IValue& d, const string& k, double def) {
    if (!idict_has(d, k)) return def;
    return ival_double(idict_get(d, k));
}
static bool cfg_b(const IValue& d, const string& k, bool def) {
    if (!idict_has(d, k)) return def;
    return ival_bool(idict_get(d, k));
}
static string cfg_s(const IValue& d, const string& k, const string& def) {
    if (!idict_has(d, k)) return def;
    return ival_str(idict_get(d, k));
}
static vector<int> cfg_il(const IValue& d, const string& k, vector<int> def = {}) {
    if (!idict_has(d, k)) return def;
    auto v = ival_int_list(idict_get(d, k));
    vector<int> out; out.reserve(v.size());
    for (auto x : v) out.push_back((int)x);
    return out;
}
static vector<float> cfg_fl(const IValue& d, const string& k, vector<float> def = {}) {
    if (!idict_has(d, k)) return def;
    return ival_float_list(idict_get(d, k));
}

struct CoreCfg {
    int d_model = 1024, n_layers = 3, n_heads = 8, head_dim = 64;
    int mlp_hidden = 2048, conv_kernel = 5, head_hid = 256, chunk = 256;
    bool use_frontier = false, core_dilation_residual = false;
    string core_dilation_mode = "post";
};
struct NtCfg {
    int d_model = 256, n_layers = 1, n_heads = 2, head_dim = 16;
    int mlp_hidden = 512, conv_kernel = 5, chunk = 256;
    vector<int> patch_sizes;
    bool use_frontier = false;
};
struct BtCfg {
    int d_model = 256, n_layers = 1, n_heads = 2, head_dim = 16;
    int mlp_hidden = 512, conv_kernel = 3, patch_size = 8, chunk = 256;
    vector<int> dilations;
    bool use_frontier = false;
};
struct FusionCfg {
    int hid = 128, n_retrieval_channels = 40;
    int wide_hid = 0;
    int temporal_dim = 0, temporal_layers = 0, temporal_kernel = 3;
    vector<int> temporal_dilations, temporal_long_dilations;
    int temporal_long_layers = 0;
    int temporal_wide_dim = 0, temporal_wide_layers = 0, temporal_wide_kernel = 3;
    vector<int> temporal_wide_dilations, temporal_wide_long_dilations;
    int temporal_wide_long_layers = 0;
    int temporal_ultra_dim = 0, temporal_ultra_layers = 0, temporal_ultra_kernel = 3;
    vector<int> temporal_ultra_dilations, temporal_ultra_windows;
    int deep_hid = 0, deep_extra_layers = 0;
    int deep_expand_blocks = 0, deep_expand_hid = 0;
    string deep_expand_arch = "gelu";
    int deep_expand_hex = 0;
    int deep_expand_hier_units = 0, deep_expand_hier_dim = 0;
    int deep_expand_thought_dim = 0;
    int deep_expand_superpos_dim = 0;
    int deep_expand_superpos_loop = 0;
    int deep_expand_meta_monitor = 0;
    int deep_expand_reason_gate = 0;
    int deep_expand_freeform_self = 0;
    int deep_expand_logic_templates = 0;
    int deep_expand_sdft_bridge = 0;
    int deep_expand_icl_bridge = 0;
    int deep_expand_multilevel_parse = 0;
    int concept_field_units = 0, concept_field_dim = 0;
    int concept_field_param_backed = 0;
    int rich_head_hid = 0, rich_channels = 0;
    int long_dim = 0;
    bool hidden_dilation = false;
    bool use_bayes_fusion = true;
    bool fusion_hash_enabled = false, include_hash_memory = false;
    vector<float> retrieval_channel_mask;
    vector<int> core_extra_arith_dummy;
};
struct LongCfg {
    int dim = 768, n_layers = 12, n_heads = 8, head_dim = 64;
    int mlp_hidden = 1792, conv_kernel = 5, chunk = 256;
    int head_hid = 256;
    double dropout = 0.0;
    int long_ctx_layers = 0, long_ctx_mlp_hidden = 384;
    double long_ctx_decay_bias = -6.5;
    bool retrieval_inject = false;
    int retrieval_channels = 40, retrieval_hist_lags = 1;
    bool per_bit_gate = false;
    int dilation_residual_layers = 0;
    vector<int> dilation_residual_windows;
    int dilation_residual_mlp_hidden = 0;
    bool dilation_retr_film = false, inblock_dilation = false, core_inject = false;
    int core_inject_dim = 0;
    string mode = "logits";
    vector<float> retrieval_channel_mask;
};
struct DefMemCfg {
    int slots = 0, key_dim = 128, topk = 8, value_dim = 256, chunk = 256;
    int concept_capacity = 0;
};
struct LexCfg {
    int concepts = 0, members = 24, key_dim = 48, top_concepts = 32, top_members = 8, chunk = 64;
};
struct Config {
    CoreCfg core;
    NtCfg nt;
    BtCfg bt;
    FusionCfg fusion;
    LongCfg lb;
    DefMemCfg dm1, dm2;
    LexCfg lex;
    int n_retrieval_channels = 40;
    int64_t declared_params = 0;
};

static const int V74_BIT_FEAT_DIM = 29;
static const int V74_HEX_FEAT_DIM = 64;
static const int V74_BYTE_FEAT_DIM = 33;
static const int V74_ANALYTIC_FDIM = 126;

struct V74GenOpts {
    int max_new_bytes = 160;
    bool greedy = false;
    bool byte_decode = true;
    float temperature = 0.85f;
    int top_k = 64;
    float top_p = 0.92f;
    float min_p = 0.02f;
    float repetition_penalty = 1.1f;
    int repetition_window = 128;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int no_repeat_ngram = 4;
    bool stop_on_sentence = false;
    int stop_min_bytes = 0;
    bool stop_on_newline = false;
    bool utf8_clean = true;
    uint64_t seed = 7401;
};

struct SuperposOut {
    Tensor bit_logits;
    Tensor aux_logits;
    Tensor context;
    Tensor hier;
    Tensor reason;
    Tensor monitor_lanes;
    Tensor meta_g;
    Tensor template_pi;
};

struct V74Utf8State {
    int need = 0;
    int lo = 0x80, hi = 0xBF;
};

static bool v74_utf8_step(const V74Utf8State& st, uint8_t v, V74Utf8State& nx) {
    nx = V74Utf8State();
    if (st.need > 0) {
        if ((int)v < st.lo || (int)v > st.hi) return false;
        nx.need = st.need - 1;
        nx.lo = 0x80;
        nx.hi = 0xBF;
        return true;
    }
    if (v == '\n' || v == '\t' || (v >= 0x20 && v <= 0x7E)) return true;
    if (v >= 0xC2 && v <= 0xDF) {
        nx.need = 1; nx.lo = 0x80; nx.hi = 0xBF; return true;
    }
    if (v >= 0xE1 && v <= 0xEC) {
        nx.need = 2; nx.lo = 0x80; nx.hi = 0xBF; return true;
    }
    if (v == 0xE0) {
        nx.need = 2; nx.lo = 0xA0; nx.hi = 0xBF; return true;
    }
    if (v == 0xED) {
        nx.need = 2; nx.lo = 0x80; nx.hi = 0x9F; return true;
    }
    if (v == 0xEE || v == 0xEF) {
        nx.need = 2; nx.lo = 0x80; nx.hi = 0xBF; return true;
    }
    if ((v >= 0xF1 && v <= 0xF3)) {
        nx.need = 3; nx.lo = 0x80; nx.hi = 0xBF; return true;
    }
    if (v == 0xF0) {
        nx.need = 3; nx.lo = 0x90; nx.hi = 0xBF; return true;
    }
    if (v == 0xF4) {
        nx.need = 3; nx.lo = 0x80; nx.hi = 0x8F; return true;
    }
    return false;
}

static int64_t v74_expand_block_cost(const string& arch, int64_t H) {
    if (arch == "symbiotic") return 3 * H * H + 4 * H + 1;
    return 2 * H * H + 4 * H;
}
static int64_t v74_expand_analytic_cost(int64_t H) {
    // Three parallel projections (bit 29 / hex 64 / byte 9 = 102) plus
    // 3 output biases and 3 learned branch scales (3H).
    return H * V74_ANALYTIC_FDIM + 6 * H;
}
static int64_t v74_expand_hier_cost(int64_t N, int64_t K, int64_t h) {
    return 3 * N * K + 3 * N * 8 + (K * h + K) + 2 * (K * K + K) + 8 + 3 + 3;
}
static bool v74_is_expand_key(const string& n) {
    return n.rfind("fusion.deep_expand.", 0) == 0 ||
           n.rfind("fusion.deep_expand_out.", 0) == 0 ||
           n.rfind("fusion.deep_expand_analytic.", 0) == 0 ||
           n.rfind("fusion.deep_expand_enc_", 0) == 0 ||
           n.rfind("fusion.deep_expand_hier.", 0) == 0 ||
           n.rfind("fusion.deep_expand_thought.", 0) == 0 ||
           n.rfind("fusion.deep_expand_concept.", 0) == 0 ||
           n.rfind("fusion.superpos.", 0) == 0;
}

static int64_t v74_expand_concept_read_cost(int64_t K, int64_t h) {
    return K * h + K + 2 * (K * K + K) + 8 + 3 + 3;
}

static bool v74_is_concept_buffer_key(const string& n) {
    return n.rfind("fusion.concept_field.", 0) == 0 ||
           n.rfind("fusion.param_field.", 0) == 0;
}

static const int V74_THOUGHT_HORIZONS = 4;
static const int V74_THOUGHT_AUX_DIM = V74_THOUGHT_HORIZONS * 8;
static int64_t v74_expand_thought_cost(int64_t D, int64_t h, int64_t H) {
    // Gated recurrent byte-level thought state:
    // in_proj (h->D), 4 x D*D recurrence/gate matrices, 3 x D biases,
    // out_proj (D->H), hier_proj (D->h), direct head (D->8),
    // auxiliary multi-horizon head (D->32).
    return D * h + 4 * D * D + 3 * D + H * D + H + h * D + h +
           8 * D + 8 + V74_THOUGHT_AUX_DIM * D + V74_THOUGHT_AUX_DIM;
}

static vector<float> v74_concept_feature_vec(const vector<uint8_t>& s, int K, int layer) {
    vector<float> v((size_t)K, 0.0f);
    if (K <= 0) return v;
    double inv = s.empty() ? 0.0 : 1.0 / (double)s.size();
    if (layer == 0) {
        // BIT layer: per-bit-plane one densities + popcount distribution.
        double ones[8] = {0,0,0,0,0,0,0,0};
        for (uint8_t c : s)
            for (int b = 0; b < 8; ++b)
                if ((c >> (7 - b)) & 1) ones[b] += 1.0;
        for (int b = 0; b < 8 && b < K; ++b)
            v[(size_t)b] += (float)(1.8 * ones[b] * inv);
        double pc[9] = {0,0,0,0,0,0,0,0,0};
        for (uint8_t c : s) {
            int n = 0; uint8_t x = c;
            while (x) { n += (int)(x & 1); x >>= 1; }
            pc[n] += 1.0;
        }
        for (int b = 0; b < 8 && 8 + b < K; ++b)
            v[(size_t)(8 + b)] += (float)(1.6 * pc[b + 1] * inv);
    } else if (layer == 1) {
        // HEX layer: 16-bin high/low nibble histogram + nibble parity.
        double nib[16] = {0};
        double hi0 = 0.0, hi1 = 0.0, lo0 = 0.0, lo1 = 0.0;
        for (uint8_t c : s) {
            uint8_t h = (uint8_t)(c >> 4), l = (uint8_t)(c & 15);
            nib[h] += 1.0; nib[l] += 1.0;
            if (h & 1) hi1 += 1.0; else hi0 += 1.0;
            if (l & 1) lo1 += 1.0; else lo0 += 1.0;
        }
        double dn = s.empty() ? 0.0 : 1.0 / (double)(2 * s.size());
        for (int n = 0; n < 16 && n < K; ++n)
            v[(size_t)n] += (float)(1.8 * nib[n] * dn);
        if (K > 16) v[16] += (float)(0.5 * (hi1 - hi0) * inv);
        if (K > 17) v[17] += (float)(0.5 * (lo1 - lo0) * inv);
        if (K > 18) {
            double h_ent = 0.0, l_ent = 0.0;
            double hc[16] = {0}, lc[16] = {0};
            for (uint8_t c : s) { hc[c >> 4] += 1.0; lc[c & 15] += 1.0; }
            for (int n = 0; n < 16; ++n) {
                double ph = hc[n] * inv, pl = lc[n] * inv;
                if (ph > 1e-12) h_ent -= ph * std::log(ph);
                if (pl > 1e-12) l_ent -= pl * std::log(pl);
            }
            v[18] += (float)(h_ent / 2.77);
            if (K > 19) v[19] += (float)(l_ent / 2.77);
        }
    } else {
        // BYTE layer: character-class fractions, length, word count.
        int cls[6] = {0, 0, 0, 0, 0, 0};
        int words = 1;
        for (uint8_t c : s) {
            int k = 5;
            if (c == 9 || c == 10 || c == 13 || c == 32) { k = 0; ++words; }
            else if (c >= 'a' && c <= 'z') k = 1;
            else if (c >= 'A' && c <= 'Z') k = 2;
            else if (c >= '0' && c <= '9') k = 3;
            else if (c >= 33 && c <= 126) k = 4;
            cls[k]++;
        }
        for (int i = 0; i < 6 && i < K; ++i)
            v[(size_t)i] += (float)(0.6 * 3.0 * (double)cls[i] * inv);
        if (K > 6) v[6] += (float)(0.6 * std::log1p((double)s.size()) / 2.0);
        if (K > 7) v[7] += (float)(0.6 * std::log1p((double)words) / 2.0);
        if (K > 8) v[8] += (float)((double)s.size() / 256.0 > 1.0 ? 1.0 : (double)s.size() / 256.0);
        if (K > 9) {
            size_t cnt[16] = {0}; size_t tot = 0;
            for (uint8_t b : s) { if (tot < 1000000000ULL) { cnt[(b >> 4) & 15]++; tot++; } }
            double n2 = 0.0, sum = 0.0;
            for (int n = 0; n < 16; ++n) {
                double f = tot ? (double)cnt[n] / (double)tot : 0.0;
                sum += f; n2 += f * f;
            }
            if (K > 9) v[9] += (float)n2;
        }
    }
    uint64_t seed = 1469598103934665603ULL ^
                    (uint64_t)(0x9e3779b97f4a7c15ULL * (uint64_t)(layer + 1));
    uint8_t p1 = 0, p2 = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        uint8_t c = s[i];
        auto add = [&](uint64_t val, float w) {
            uint64_t h = seed ^ (val + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
            h *= 1099511628211ULL;
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            v[(size_t)(h % (uint64_t)K)] += w;
        };
        add((uint64_t)c + 1, 0.55f);
        if (i >= 1) add((uint64_t)p1 * 257ULL + (uint64_t)c + 17ULL, 0.4f);
        if (i >= 2)
            add((uint64_t)p2 * 65537ULL + (uint64_t)p1 * 257ULL + (uint64_t)c + 31ULL, 0.25f);
        p2 = p1;
        p1 = c;
    }
    double n2 = 0.0;
    for (float x : v) n2 += (double)x * (double)x;
    n2 = std::sqrt(n2);
    if (n2 > 1e-8) {
        for (float& x : v) x = (float)((double)x / n2);
    } else {
        v[0] = 1.0f;
    }
    return v;
}
static vector<float> v74_bit_logit_vec(const vector<uint8_t>& s) {
    vector<float> outv(8, 0.0f);
    for (int b = 0; b < 8; ++b) {
        double ones = 0.0, zeros = 0.0;
        for (uint8_t c : s) {
            if ((c >> (7 - b)) & 1) ones += 1.0;
            else zeros += 1.0;
        }
        outv[(size_t)b] = (float)std::log((ones + 1.0) / (zeros + 1.0));
    }
    return outv;
}

static int64_t v74_concept_semantic_addr(const float* key, int K, int64_t N) {
    if (N <= 1) return 0;
    uint64_t code = 1469598103934665603ULL;
    for (int b = 0; b < 24; ++b) {
        double dot = 0.0;
        for (int k = 0; k < K; ++k) {
            uint64_t h = ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL) ^
                         ((uint64_t)(k + 1) * 0xbf58476d1ce4e5b9ULL);
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
            double r = ((double)((h >> 33) & 0xffffULL) / 32767.5) - 1.0;
            dot += r * (double)key[k];
        }
        code = (code << 1) | (dot >= 0.0 ? 1ULL : 0ULL);
    }
    return (int64_t)(code % (uint64_t)N);
}

static vector<string> v74_load_text_lines(const vector<uint8_t>& raw) {
    vector<string> lines;
    string cur;
    auto flush = [&]() {
        if (!cur.empty() && cur.back() == '\r') cur.pop_back();
        size_t a = cur.find_first_not_of(" \t\r\n");
        if (a != string::npos) {
            size_t b = cur.find_last_not_of(" \t\r\n");
            lines.push_back(cur.substr(a, b - a + 1));
        }
        cur.clear();
    };
    for (uint8_t c : raw) {
        if (c == '\n') flush();
        else cur.push_back((char)c);
    }
    flush();
    return lines;
}
static void v74_parse_concept_line(const string& line, string& word_s, string& def_s) {
    size_t sep = line.find(" => ");
    if (sep != string::npos) {
        word_s = line.substr(0, sep);
        def_s = line.substr(sep + 4);
        return;
    }
    sep = line.find(": ");
    if (sep != string::npos) {
        word_s = line.substr(0, sep);
        def_s = line.substr(sep + 2);
    } else {
        word_s = line;
        def_s = line;
    }
}

static void v74_encode_concept_rows(const vector<string>& lines, size_t pos,
                                    int64_t cnt, int K, vector<float>& rows) {
    int64_t rw = 3 * (int64_t)K + 24;
    rows.assign((size_t)(cnt * rw), 0.0f);
    if (cnt <= 0) return;
    vector<float> r0((size_t)(cnt * rw), 0.0f);
    vector<float> r1((size_t)(cnt * rw), 0.0f);
    vector<float> r2((size_t)(cnt * rw), 0.0f);
    // Three parallel bit / hex / byte intake workers fill disjoint layer vectors.
    auto worker = [&](int layer, vector<float>& dst) {
        for (int64_t i = 0; i < cnt; ++i) {
            const string& line = lines[pos + (size_t)i];
            string word_s, def_s;
            v74_parse_concept_line(line, word_s, def_s);
            const string& src_s = layer == 0 ? word_s : (layer == 1 ? def_s : line);
            const string& val_s = layer == 0 ? word_s : (layer == 1 ? def_s : line);
            vector<uint8_t> src(src_s.begin(), src_s.end());
            vector<uint8_t> val(val_s.begin(), val_s.end());
            auto kf = v74_concept_feature_vec(src, K, layer);
            auto vv = v74_bit_logit_vec(val);
            size_t base = (size_t)((int64_t)i * rw);
            size_t koff = (size_t)(layer * K);
            size_t voff = (size_t)(3 * K + layer * 8);
            for (int k = 0; k < K; ++k) dst[base + koff + (size_t)k] = kf[(size_t)k];
            for (int b = 0; b < 8; ++b) dst[base + voff + (size_t)b] = vv[(size_t)b];
        }
    };
    std::thread t0(worker, 0, std::ref(r0));
    std::thread t1(worker, 1, std::ref(r1));
    std::thread t2(worker, 2, std::ref(r2));
    t0.join(); t1.join(); t2.join();
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = r0[i] + r1[i] + r2[i];
}

static vector<string> v74_extract_multilevel_concepts(const string& text,
                                                       int64_t max_lines) {
    vector<string> out;
    if (max_lines <= 0 || text.empty()) return out;
    string clean;
    clean.reserve(text.size());
    bool ws = false;
    for (unsigned char c : text) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
        if (c < 32) continue;
        if (c == ' ') {
            if (!ws) { clean.push_back(' '); ws = true; }
        } else {
            clean.push_back((char)c);
            ws = false;
        }
    }
    while (!clean.empty() && clean.front() == ' ') clean.erase(clean.begin());
    while (!clean.empty() && clean.back() == ' ') clean.pop_back();
    if (clean.empty()) return out;
    auto safe = [](string s) {
        for (auto& c : s) if (c == '\n' || c == '\r') c = ' ';
        size_t p = 0;
        while ((p = s.find("=>", p)) != string::npos) {
            s.erase(p, 2); s.insert(p, "to");
            p += 2;
        }
        return s;
    };
    vector<string> chunks;
    string cur;
    for (size_t i = 0; i < clean.size(); ++i) {
        char c = clean[i];
        cur.push_back(c);
        bool end = (c == '.' || c == '!' || c == '?' || c == ';');
        if (end || cur.size() >= 150) {
            while (!cur.empty() && cur.front() == ' ') cur.erase(cur.begin());
            while (!cur.empty() && cur.back() == ' ') cur.pop_back();
            if (cur.size() >= 20) chunks.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 12) chunks.push_back(cur);
    if (chunks.empty()) chunks.push_back(clean.substr(0, std::min<size_t>(clean.size(), 160)));
    // Level 1/2: phrase/sentence concepts.
    int64_t chunk_budget = std::min<int64_t>((int64_t)chunks.size(),
                                             std::max<int64_t>(1, max_lines / 2));
    for (int64_t i = 0; i < chunk_budget && (int64_t)out.size() < max_lines; ++i) {
        string ch = safe(chunks[(size_t)i]);
        string key = ch.substr(0, std::min<size_t>(ch.size(), 48));
        size_t sp = key.rfind(' ');
        if (sp != string::npos && sp >= 16) key.resize(sp);
        out.push_back(key + " => " + ch);
    }
    // Level 3: lexical concepts mapped to their sentence context.
    vector<string> words;
    string w;
    for (unsigned char c : clean) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '\'') {
            w.push_back((char)((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
        } else if (!w.empty()) {
            if (w.size() >= 4) words.push_back(w);
            w.clear();
        }
    }
    if (w.size() >= 4) words.push_back(w);
    vector<string> uniq_w;
    for (auto& x : words) {
        bool seen = false;
        for (auto& y : uniq_w) if (x == y) { seen = true; break; }
        if (!seen) uniq_w.push_back(x);
        if (uniq_w.size() >= 24) break;
    }
    for (auto& uw : uniq_w) {
        if ((int64_t)out.size() >= max_lines) break;
        for (auto& ch : chunks) {
            string lc = ch;
            for (auto& c : lc) c = (char)std::tolower((unsigned char)c);
            if (lc.find(uw) != string::npos) {
                string key = uw;
                out.push_back(key + " => " + safe(ch));
                break;
            }
        }
    }
    // Level 4: bigram/phrase concepts if room remains.
    for (auto& ch : chunks) {
        if ((int64_t)out.size() >= max_lines) break;
        string words_in;
        vector<string> ws;
        for (unsigned char c : ch) {
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
                words_in.push_back((char)std::tolower(c));
            } else if (!words_in.empty()) {
                if (words_in.size() >= 3) ws.push_back(words_in);
                words_in.clear();
            }
        }
        if (words_in.size() >= 3) ws.push_back(words_in);
        if (ws.size() >= 2) {
            string phrase = ws[0] + " " + ws[1];
            out.push_back(phrase + " => " + safe(ch));
        }
    }
    if ((int64_t)out.size() > max_lines) out.resize((size_t)max_lines);
    return out;
}

struct V74ConceptPrefetch {
    const vector<string>* lines = nullptr;
    int64_t chunk = 1;
    int K = 32;
    size_t max_q = 4;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv, cv_space;
    std::deque<std::pair<int64_t, vector<float>>> q;
    size_t cursor = 0;
    bool done = false;
    bool stop = false;

    void start(const vector<string>& ls, int64_t chunk_, int K_, size_t max_q_) {
        lines = &ls; chunk = std::max<int64_t>(1, chunk_); K = K_; max_q = max_q_;
        worker = std::thread([this]() {
            while (true) {
                size_t pos = 0;
                int64_t cnt = 0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_space.wait(lk, [&]() { return stop || q.size() < max_q; });
                    if (stop) break;
                    if (cursor >= lines->size()) {
                        done = true;
                        cv.notify_all();
                        break;
                    }
                    pos = cursor;
                    cnt = (int64_t)std::min<size_t>((size_t)chunk, lines->size() - pos);
                    cursor += (size_t)cnt;
                }
                vector<float> rows;
                v74_encode_concept_rows(*lines, pos, cnt, K, rows);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    q.push_back({cnt, std::move(rows)});
                }
                cv.notify_all();
            }
        });
    }
    bool pop(int64_t& cnt, vector<float>& rows) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return !q.empty() || done; });
        if (q.empty()) return false;
        cnt = q.front().first;
        rows = std::move(q.front().second);
        q.pop_front();
        cv_space.notify_one();
        return true;
    }
    void finish() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_space.notify_all();
        if (worker.joinable()) worker.join();
    }
    ~V74ConceptPrefetch() { finish(); }
};

static Config parse_config(const IValue& root) {
    Config c;
    auto cc = idict_get(root, "core_config");
    c.core.d_model = (int)cfg_i(cc, "d_model", 1024);
    c.core.n_layers = (int)cfg_i(cc, "n_layers", 3);
    c.core.n_heads = (int)cfg_i(cc, "n_heads", 8);
    c.core.head_dim = (int)cfg_i(cc, "head_dim", 64);
    c.core.mlp_hidden = (int)cfg_i(cc, "mlp_hidden", 2048);
    c.core.conv_kernel = (int)cfg_i(cc, "conv_kernel", 5);
    c.core.head_hid = (int)cfg_i(cc, "head_hid", 256);
    c.core.chunk = (int)cfg_i(cc, "chunk", 256);
    c.core.use_frontier = cfg_b(cc, "use_frontier", false);
    c.core.core_dilation_residual = cfg_b(cc, "core_dilation_residual", false);
    c.core.core_dilation_mode = cfg_s(cc, "core_dilation_mode", "post");
    if (cfg_i(cc, "hash_buckets", 0) > 0 || cfg_i(cc, "long_mem_buckets", 0) > 0)
        throw std::runtime_error("v74 adapter: hashed core memory is not active in promoted checkpoint");
    if (c.core.use_frontier)
        throw std::runtime_error("v74 adapter: frontier core modules are inactive in promoted checkpoint");
    auto nc = idict_get(root, "notokenlm_config");
    c.nt.d_model = (int)cfg_i(nc, "d_model", 256);
    c.nt.n_layers = (int)cfg_i(nc, "n_layers", 1);
    c.nt.n_heads = (int)cfg_i(nc, "n_heads", 2);
    c.nt.head_dim = (int)cfg_i(nc, "head_dim", 16);
    c.nt.mlp_hidden = (int)cfg_i(nc, "mlp_hidden", 512);
    c.nt.conv_kernel = (int)cfg_i(nc, "conv_kernel", 5);
    c.nt.chunk = (int)cfg_i(nc, "chunk", 256);
    c.nt.patch_sizes = cfg_il(nc, "patch_sizes", {4, 16});
    c.nt.use_frontier = cfg_b(nc, "use_frontier", false);
    if (cfg_i(nc, "hash_buckets", 0) > 0)
        throw std::runtime_error("v74 adapter: hashed notokenlm memory is not active in promoted checkpoint");
    if (c.nt.use_frontier)
        throw std::runtime_error("v74 adapter: notokenlm frontier modules are inactive in promoted checkpoint");
    auto bc = idict_get(root, "bytelm_config");
    c.bt.d_model = (int)cfg_i(bc, "d_model", 256);
    c.bt.n_layers = (int)cfg_i(bc, "n_layers", 1);
    c.bt.n_heads = (int)cfg_i(bc, "n_heads", 2);
    c.bt.head_dim = (int)cfg_i(bc, "head_dim", 16);
    c.bt.mlp_hidden = (int)cfg_i(bc, "mlp_hidden", 512);
    c.bt.conv_kernel = (int)cfg_i(bc, "conv_kernel", 3);
    c.bt.patch_size = (int)cfg_i(bc, "patch_size", 8);
    c.bt.chunk = (int)cfg_i(bc, "chunk", 256);
    c.bt.dilations = cfg_il(bc, "dilations", {1, 2, 4, 8});
    c.bt.use_frontier = cfg_b(bc, "use_frontier", false);
    if (cfg_i(bc, "hash_buckets", 0) > 0)
        throw std::runtime_error("v74 adapter: hashed bytelm memory is not active in promoted checkpoint");
    if (c.bt.use_frontier)
        throw std::runtime_error("v74 adapter: bytelm frontier modules are inactive in promoted checkpoint");
    c.n_retrieval_channels = (int)cfg_i(root, "n_retrieval_channels", 40);
    auto& f = c.fusion;
    f.hid = (int)cfg_i(root, "fusion_hid", 128);
    f.n_retrieval_channels = c.n_retrieval_channels;
    f.wide_hid = (int)cfg_i(root, "fusion_wide_hid", 0);
    f.temporal_dim = (int)cfg_i(root, "fusion_temporal_dim", 0);
    f.temporal_layers = (int)cfg_i(root, "fusion_temporal_layers", 2);
    f.temporal_dilations = cfg_il(root, "fusion_temporal_dilations", {1,2,4,8,16,32});
    f.temporal_kernel = (int)cfg_i(root, "fusion_temporal_kernel", 3);
    f.temporal_long_dilations = cfg_il(root, "fusion_temporal_long_dilations", {});
    f.temporal_long_layers = (int)cfg_i(root, "fusion_temporal_long_layers", 0);
    f.temporal_wide_dim = (int)cfg_i(root, "fusion_temporal_wide_dim", 0);
    f.temporal_wide_layers = (int)cfg_i(root, "fusion_temporal_wide_layers", 2);
    f.temporal_wide_dilations = cfg_il(root, "fusion_temporal_wide_dilations", {1,2,4,8,16,32});
    f.temporal_wide_long_dilations = cfg_il(root, "fusion_temporal_wide_long_dilations", {});
    f.temporal_wide_long_layers = (int)cfg_i(root, "fusion_temporal_wide_long_layers", 0);
    f.temporal_wide_kernel = (int)cfg_i(root, "fusion_temporal_wide_kernel", 3);
    f.temporal_ultra_dim = (int)cfg_i(root, "fusion_temporal_ultra_dim", 0);
    f.temporal_ultra_layers = (int)cfg_i(root, "fusion_temporal_ultra_layers", 2);
    f.temporal_ultra_dilations = cfg_il(root, "fusion_temporal_ultra_dilations", {1,4,16,64,256,1024,2048,4096});
    f.temporal_ultra_kernel = (int)cfg_i(root, "fusion_temporal_ultra_kernel", 3);
    f.temporal_ultra_windows = cfg_il(root, "fusion_temporal_ultra_windows", {64,256,1024,4096});
    f.deep_hid = (int)cfg_i(root, "fusion_deep_hid", 0);
    f.deep_extra_layers = (int)cfg_i(root, "fusion_deep_extra_layers", 0);
    f.deep_expand_blocks = (int)cfg_i(root, "fusion_deep_expand_blocks", 0);
    f.deep_expand_hid = (int)cfg_i(root, "fusion_deep_expand_hid",
                                   f.deep_expand_blocks > 0 ? f.deep_hid : 0);
    f.deep_expand_arch = cfg_s(root, "fusion_deep_expand_arch", "gelu");
    if (f.deep_expand_arch == "swiglu" || f.deep_expand_arch == "gated_swiglu")
        f.deep_expand_arch = "symbiotic";
    f.deep_expand_hex = cfg_b(root, "fusion_deep_expand_hex", false) ? 1 : 0;
    f.deep_expand_hier_units = (int)cfg_i(root, "fusion_deep_expand_hier_units", 0);
    f.deep_expand_hier_dim = (int)cfg_i(root, "fusion_deep_expand_hier_dim", 0);
    f.deep_expand_thought_dim = (int)cfg_i(root, "fusion_deep_expand_thought_dim", 0);
    f.deep_expand_superpos_dim = (int)cfg_i(root, "fusion_deep_expand_superpos_dim", 0);
    f.deep_expand_superpos_loop = (int)cfg_i(root, "fusion_deep_expand_superpos_loop", 0);
    f.deep_expand_meta_monitor = (int)cfg_i(root, "fusion_deep_expand_meta_monitor", 0);
    f.deep_expand_reason_gate = (int)cfg_i(root, "fusion_deep_expand_reason_gate", 0);
    f.deep_expand_freeform_self = (int)cfg_i(root, "fusion_deep_expand_freeform_self", 0);
    f.deep_expand_logic_templates = (int)cfg_i(root, "fusion_deep_expand_logic_templates", 0);
    f.deep_expand_sdft_bridge = (int)cfg_i(root, "fusion_deep_expand_sdft_bridge", 0);
    f.deep_expand_icl_bridge = (int)cfg_i(root, "fusion_deep_expand_icl_bridge", 0);
    f.deep_expand_multilevel_parse = (int)cfg_i(root, "fusion_deep_expand_multilevel_parse", 0);
    if (f.deep_expand_superpos_dim < 0)
        throw std::runtime_error("v74 fusion_deep_expand_superpos_dim must be >= 0");
    f.concept_field_units = (int)cfg_i(root, "fusion_concept_field_units", 0);
    f.concept_field_dim = (int)cfg_i(root, "fusion_concept_field_dim", 0);
    f.concept_field_param_backed = (int)cfg_i(root, "fusion_concept_field_param_backed", 0);
    if (f.concept_field_param_backed != 0 && f.concept_field_param_backed != 1)
        throw std::runtime_error("v74 invalid concept_field_param_backed");
    if (f.deep_expand_thought_dim < 0)
        throw std::runtime_error("v74 fusion_deep_expand_thought_dim must be >= 0");
    if ((f.concept_field_units > 0) != (f.concept_field_dim > 0) ||
        f.concept_field_units < 0 || f.concept_field_dim < 0)
        throw std::runtime_error("v74 invalid concept field config");
    if ((f.deep_expand_hier_units > 0) != (f.deep_expand_hier_dim > 0))
        throw std::runtime_error("v74 deep expansion hierarchy units/dim must both be set");
    if (f.deep_expand_arch != "gelu" && f.deep_expand_arch != "symbiotic")
        throw std::runtime_error("v74 deep expansion unknown arch: " + f.deep_expand_arch);
    if (f.deep_expand_blocks > 0) {
        if (f.deep_hid <= 0)
            throw std::runtime_error("v74 deep expansion requires fusion_deep_hid>0");
        if (f.deep_expand_hid <= 0) f.deep_expand_hid = f.deep_hid;
        if (f.deep_expand_hid != f.deep_hid)
            throw std::runtime_error("v74 deep expansion hidden must equal fusion_deep_hid");
    }
    f.rich_head_hid = (int)cfg_i(root, "fusion_rich_head_hid", 0);
    f.rich_channels = (int)cfg_i(root, "fusion_rich_channels", 0);
    f.hidden_dilation = cfg_b(root, "fusion_hidden_dilation", false);
    f.use_bayes_fusion = cfg_b(root, "use_bayes_fusion", true);
    f.fusion_hash_enabled = cfg_b(root, "fusion_hash_enabled", false);
    f.include_hash_memory = cfg_b(root, "include_hash_memory", false);
    {
        auto rmv = idict_get(root, "retrieval_channel_mask", false);
        if (rmv.isList() || rmv.isTuple())
            f.retrieval_channel_mask = ival_float_list(rmv);
        else
            f.retrieval_channel_mask.assign(c.n_retrieval_channels, 1.0f);
    }
    if ((int)f.retrieval_channel_mask.size() != c.n_retrieval_channels)
        throw std::runtime_error("v74 retrieval mask length mismatch");
    if (f.fusion_hash_enabled || f.include_hash_memory)
        throw std::runtime_error("v74 adapter: fusion hash memory is not active in promoted checkpoint");
    auto& l = c.lb;
    l.dim = (int)cfg_i(root, "long_branch_dim", 768);
    l.n_layers = (int)cfg_i(root, "long_branch_layers", 12);
    l.n_heads = (int)cfg_i(root, "long_branch_heads", 8);
    l.head_dim = (int)cfg_i(root, "long_branch_head_dim", 64);
    l.mlp_hidden = (int)cfg_i(root, "long_branch_mlp_hidden", 1792);
    l.conv_kernel = (int)cfg_i(root, "long_branch_conv_kernel", 5);
    l.chunk = (int)cfg_i(root, "long_branch_chunk", 256);
    l.mode = cfg_s(root, "long_branch_mode", "logits");
    l.head_hid = (int)cfg_i(root, "long_branch_head_hid", 256);
    l.dropout = cfg_f(root, "long_branch_dropout", 0.0);
    l.long_ctx_layers = (int)cfg_i(root, "long_branch_long_ctx_layers", 0);
    l.long_ctx_mlp_hidden = (int)cfg_i(root, "long_branch_long_ctx_mlp_hidden", 384);
    l.long_ctx_decay_bias = cfg_f(root, "long_branch_long_ctx_decay_bias", -6.5);
    l.retrieval_inject = cfg_b(root, "long_branch_retrieval_inject", false);
    l.retrieval_channels = c.n_retrieval_channels;
    l.retrieval_hist_lags = (int)cfg_i(root, "long_branch_retrieval_hist_lags", 1);
    l.per_bit_gate = cfg_b(root, "long_branch_per_bit_gate", false);
    l.dilation_residual_layers = (int)cfg_i(root, "long_branch_dilation_residual_layers", 0);
    l.dilation_residual_windows = cfg_il(root, "long_branch_dilation_residual_windows", {});
    l.dilation_residual_mlp_hidden = (int)cfg_i(root, "long_branch_dilation_residual_mlp_hidden", 0);
    l.dilation_retr_film = cfg_b(root, "long_branch_dilation_retr_film", false);
    l.inblock_dilation = cfg_b(root, "long_branch_inblock_dilation", false);
    l.core_inject = cfg_b(root, "long_branch_core_inject", false);
    l.core_inject_dim = (int)cfg_i(root, "long_branch_core_inject_dim", 0);
    l.retrieval_channel_mask = f.retrieval_channel_mask;
    bool lb_fuse_hidden = cfg_b(root, "long_branch_fuse_hidden", false);
    f.long_dim = (lb_fuse_hidden && l.dim > 0 && l.mode == "logits") ? l.dim : 0;
    if (l.retrieval_hist_lags > 1)
        throw std::runtime_error("v74 adapter: retrieval_hist_lags>1 not expected in v74");
    if (l.mode != "logits" && l.mode != "hidden")
        throw std::runtime_error("bad long branch mode");
    if (l.inblock_dilation || l.dilation_retr_film || l.dilation_residual_mlp_hidden > 0 ||
        !l.dilation_residual_windows.empty())
        throw std::runtime_error("v74 adapter: unsupported inactive long-branch option");
    if (l.core_inject || f.hidden_dilation || f.rich_head_hid > 0)
        throw std::runtime_error("v74 adapter: unsupported inactive fusion option");
    c.dm1.slots = (int)cfg_i(root, "definition_memory_slots", 0);
    c.dm1.key_dim = (int)cfg_i(root, "definition_memory_key_dim", 128);
    c.dm1.topk = (int)cfg_i(root, "definition_memory_topk", 8);
    c.dm1.value_dim = (int)cfg_i(root, "definition_memory_value_dim", 256);
    c.dm1.chunk = (int)cfg_i(root, "definition_memory_chunk", 256);
    c.dm1.concept_capacity = (int)cfg_i(root, "definition_memory_concept_capacity", 0);
    c.dm2.slots = (int)cfg_i(root, "definition_memory2_slots", 0);
    c.dm2.key_dim = (int)cfg_i(root, "definition_memory2_key_dim", 128);
    c.dm2.topk = (int)cfg_i(root, "definition_memory2_topk", 8);
    c.dm2.value_dim = (int)cfg_i(root, "definition_memory2_value_dim", 256);
    c.dm2.chunk = (int)cfg_i(root, "definition_memory2_chunk", 256);
    c.dm2.concept_capacity = (int)cfg_i(root, "definition_memory2_concept_capacity", 0);
    c.lex.concepts = (int)cfg_i(root, "definition_lexicon_concepts", 0);
    c.lex.members = (int)cfg_i(root, "definition_lexicon_members", 24);
    c.lex.key_dim = (int)cfg_i(root, "definition_lexicon_key_dim", 48);
    c.lex.top_concepts = (int)cfg_i(root, "definition_lexicon_top_concepts", 32);
    c.lex.top_members = (int)cfg_i(root, "definition_lexicon_top_members", 8);
    c.lex.chunk = (int)cfg_i(root, "definition_lexicon_chunk", 64);
    return c;
}

struct Checkpoint {
    Config cfg;
    std::map<string, Tensor> W;
    std::map<string, Tensor> opt;
    string format;
    int64_t declared_params = 0;
};

static Checkpoint load_checkpoint_pt(const string& path, torch::Device dev) {
    caffe2::serialize::PyTorchStreamReader reader(path);
    auto iv = torch::jit::readArchiveAndTensors(
        "", "data", "data/", std::nullopt, std::nullopt,
        torch::Device(torch::kCPU), reader);
    if (!iv.isGenericDict()) throw std::runtime_error("v74 checkpoint root is not a dict");
    Checkpoint ck;
    ck.format = ival_str(idict_get(iv, "format"));
    if (ck.format != "sscf-bitfirst-unified-v5")
        throw std::runtime_error("unexpected v74 checkpoint format: " + ck.format);
    ck.cfg = parse_config(idict_get(iv, "config"));
    auto wid = idict_get(iv, "weights");
    if (!wid.isGenericDict()) throw std::runtime_error("v74 weights is not a dict");
    int64_t total = 0;
    for (const auto& kv : wid.toGenericDict()) {
        if (!kv.key().isString() || !kv.value().isTensor())
            throw std::runtime_error("v74 weights entry malformed");
        string name = string(kv.key().toStringRef());
        Tensor t = kv.value().toTensor();
        if (t.scalar_type() != torch::kFloat32) t = t.to(torch::kFloat32);
        t = t.detach().contiguous().to(dev);
        total += t.numel();
        ck.W[name] = t;
    }
    auto ext = idict_get(iv, "cpp_extension", false);
    if (ext.isGenericDict()) {
        auto ew = idict_get(ext, "weights", false);
        if (ew.isGenericDict()) {
            for (const auto& kv : ew.toGenericDict()) {
                if (!kv.key().isString() || !kv.value().isTensor())
                    throw std::runtime_error("v74 cpp_extension weights malformed");
                string name = string(kv.key().toStringRef());
                Tensor t = kv.value().toTensor();
                if (t.scalar_type() != torch::kFloat32) t = t.to(torch::kFloat32);
                t = t.detach().contiguous().to(dev);
                total += t.numel();
                ck.W[name] = t;
            }
        }
        auto eo = idict_get(ext, "opt", false);
        if (eo.isGenericDict()) {
            for (const auto& kv : eo.toGenericDict()) {
                if (!kv.key().isString() || !kv.value().isTensor())
                    throw std::runtime_error("v74 cpp_extension opt malformed");
                ck.opt[string(kv.key().toStringRef())] =
                    kv.value().toTensor().detach().to(dev);
            }
        }
    }
    ck.declared_params = total;
    return ck;
}

struct CfgCodec {
    vector<int64_t> v;
    size_t pos = 0;
    void put_i(int64_t x) { v.push_back(x); }
    void put_b(bool x) { v.push_back(x ? 1 : 0); }
    void put_f(float x) { v.push_back(fbits(x)); }
    void put_d(double x) { put_f((float)x); }
    void put_vi(const vector<int>& a) {
        put_i((int64_t)a.size());
        for (int x : a) put_i(x);
    }
    void put_vf(const vector<float>& a) {
        put_i((int64_t)a.size());
        for (float x : a) put_f(x);
    }
    int64_t get_i() {
        if (pos >= v.size()) throw std::runtime_error("truncated v74 config codec");
        return v[pos++];
    }
    bool get_b() { return get_i() != 0; }
    float get_f() { return bitsf(get_i()); }
    double get_d() { return (double)get_f(); }
    vector<int> get_vi() {
        int n = (int)get_i();
        vector<int> a;
        a.reserve(std::max(0, n));
        for (int i = 0; i < n; ++i) a.push_back((int)get_i());
        return a;
    }
    vector<float> get_vf() {
        int n = (int)get_i();
        vector<float> a;
        a.reserve(std::max(0, n));
        for (int i = 0; i < n; ++i) a.push_back(get_f());
        return a;
    }
};

static vector<int64_t> encode_v74_cfg(const Config& c) {
    CfgCodec e;
    e.put_i(7416);
    e.put_i(c.core.d_model); e.put_i(c.core.n_layers); e.put_i(c.core.n_heads);
    e.put_i(c.core.head_dim); e.put_i(c.core.mlp_hidden); e.put_i(c.core.conv_kernel);
    e.put_i(c.core.head_hid); e.put_i(c.core.chunk);
    e.put_b(c.core.use_frontier); e.put_b(c.core.core_dilation_residual);
    int cdm = c.core.core_dilation_mode == "post" ? 0 :
              (c.core.core_dilation_mode == "pre_norm" ? 1 : 2);
    e.put_i(cdm);
    e.put_i(c.nt.d_model); e.put_i(c.nt.n_layers); e.put_i(c.nt.n_heads);
    e.put_i(c.nt.head_dim); e.put_i(c.nt.mlp_hidden); e.put_i(c.nt.conv_kernel);
    e.put_i(c.nt.chunk); e.put_vi(c.nt.patch_sizes); e.put_b(c.nt.use_frontier);
    e.put_i(c.bt.d_model); e.put_i(c.bt.n_layers); e.put_i(c.bt.n_heads);
    e.put_i(c.bt.head_dim); e.put_i(c.bt.mlp_hidden); e.put_i(c.bt.conv_kernel);
    e.put_i(c.bt.patch_size); e.put_i(c.bt.chunk); e.put_vi(c.bt.dilations);
    e.put_b(c.bt.use_frontier);
    const auto& f = c.fusion;
    e.put_i(f.hid); e.put_i(f.n_retrieval_channels); e.put_i(f.wide_hid);
    e.put_i(f.temporal_dim); e.put_i(f.temporal_layers);
    e.put_vi(f.temporal_dilations); e.put_i(f.temporal_kernel);
    e.put_vi(f.temporal_long_dilations); e.put_i(f.temporal_long_layers);
    e.put_i(f.temporal_wide_dim); e.put_i(f.temporal_wide_layers);
    e.put_vi(f.temporal_wide_dilations); e.put_vi(f.temporal_wide_long_dilations);
    e.put_i(f.temporal_wide_long_layers); e.put_i(f.temporal_wide_kernel);
    e.put_i(f.temporal_ultra_dim); e.put_i(f.temporal_ultra_layers);
    e.put_vi(f.temporal_ultra_dilations); e.put_i(f.temporal_ultra_kernel);
    e.put_vi(f.temporal_ultra_windows);
    e.put_i(f.deep_hid); e.put_i(f.deep_extra_layers);
    e.put_i(f.deep_expand_blocks); e.put_i(f.deep_expand_hid);
    e.put_i(f.deep_expand_arch == "symbiotic" ? 1 : 0);
    e.put_i(f.deep_expand_hex);
    e.put_i(f.deep_expand_hier_units); e.put_i(f.deep_expand_hier_dim);
    e.put_i(f.rich_head_hid); e.put_i(f.rich_channels); e.put_i(f.long_dim);
    e.put_b(f.hidden_dilation); e.put_b(f.use_bayes_fusion);
    e.put_b(f.fusion_hash_enabled); e.put_b(f.include_hash_memory);
    e.put_vf(f.retrieval_channel_mask);
    const auto& l = c.lb;
    e.put_i(l.dim); e.put_i(l.n_layers); e.put_i(l.n_heads); e.put_i(l.head_dim);
    e.put_i(l.mlp_hidden); e.put_i(l.conv_kernel); e.put_i(l.chunk);
    e.put_i(l.head_hid); e.put_d(l.dropout);
    e.put_i(l.long_ctx_layers); e.put_i(l.long_ctx_mlp_hidden);
    e.put_d(l.long_ctx_decay_bias);
    e.put_b(l.retrieval_inject); e.put_i(l.retrieval_channels);
    e.put_i(l.retrieval_hist_lags); e.put_b(l.per_bit_gate);
    e.put_i(l.dilation_residual_layers); e.put_vi(l.dilation_residual_windows);
    e.put_i(l.dilation_residual_mlp_hidden); e.put_b(l.dilation_retr_film);
    e.put_b(l.inblock_dilation); e.put_b(l.core_inject); e.put_i(l.core_inject_dim);
    e.put_i(l.mode == "logits" ? 0 : 1);
    e.put_vf(l.retrieval_channel_mask);
    for (const auto* dm : {&c.dm1, &c.dm2}) {
        e.put_i(dm->slots); e.put_i(dm->key_dim); e.put_i(dm->topk);
        e.put_i(dm->value_dim); e.put_i(dm->chunk); e.put_i(dm->concept_capacity);
    }
    e.put_i(c.lex.concepts); e.put_i(c.lex.members); e.put_i(c.lex.key_dim);
    e.put_i(c.lex.top_concepts); e.put_i(c.lex.top_members); e.put_i(c.lex.chunk);
    e.put_i(c.n_retrieval_channels);
    e.put_i(c.fusion.deep_expand_thought_dim);
    e.put_i(c.fusion.concept_field_units);
    e.put_i(c.fusion.concept_field_dim);
    e.put_i(c.fusion.concept_field_param_backed);
    e.put_i(c.fusion.deep_expand_superpos_dim);
    e.put_i(c.fusion.deep_expand_superpos_loop);
    e.put_i(c.fusion.deep_expand_meta_monitor);
    e.put_i(c.fusion.deep_expand_reason_gate);
    e.put_i(c.fusion.deep_expand_freeform_self);
    e.put_i(c.fusion.deep_expand_logic_templates);
    e.put_i(c.fusion.deep_expand_sdft_bridge);
    e.put_i(c.fusion.deep_expand_icl_bridge);
    e.put_i(c.fusion.deep_expand_multilevel_parse);
    return e.v;
}

static Config decode_v74_cfg(const vector<int64_t>& vec) {
    CfgCodec d;
    d.v = vec;
    int64_t ver = d.get_i();
    if (ver < 7401 || ver > 7416)
        throw std::runtime_error("unsupported v74 raw config version");
    Config c;
    auto& co = c.core;
    co.d_model = (int)d.get_i(); co.n_layers = (int)d.get_i();
    co.n_heads = (int)d.get_i(); co.head_dim = (int)d.get_i();
    co.mlp_hidden = (int)d.get_i(); co.conv_kernel = (int)d.get_i();
    co.head_hid = (int)d.get_i(); co.chunk = (int)d.get_i();
    co.use_frontier = d.get_b(); co.core_dilation_residual = d.get_b();
    int cdm = (int)d.get_i();
    co.core_dilation_mode = cdm == 0 ? "post" : (cdm == 1 ? "pre_norm" : "logits_only");
    auto& nt = c.nt;
    nt.d_model = (int)d.get_i(); nt.n_layers = (int)d.get_i();
    nt.n_heads = (int)d.get_i(); nt.head_dim = (int)d.get_i();
    nt.mlp_hidden = (int)d.get_i(); nt.conv_kernel = (int)d.get_i();
    nt.chunk = (int)d.get_i(); nt.patch_sizes = d.get_vi();
    nt.use_frontier = d.get_b();
    auto& bt = c.bt;
    bt.d_model = (int)d.get_i(); bt.n_layers = (int)d.get_i();
    bt.n_heads = (int)d.get_i(); bt.head_dim = (int)d.get_i();
    bt.mlp_hidden = (int)d.get_i(); bt.conv_kernel = (int)d.get_i();
    bt.patch_size = (int)d.get_i(); bt.chunk = (int)d.get_i();
    bt.dilations = d.get_vi(); bt.use_frontier = d.get_b();
    auto& f = c.fusion;
    f.hid = (int)d.get_i(); f.n_retrieval_channels = (int)d.get_i();
    f.wide_hid = (int)d.get_i(); f.temporal_dim = (int)d.get_i();
    f.temporal_layers = (int)d.get_i(); f.temporal_dilations = d.get_vi();
    f.temporal_kernel = (int)d.get_i();
    f.temporal_long_dilations = d.get_vi(); f.temporal_long_layers = (int)d.get_i();
    f.temporal_wide_dim = (int)d.get_i(); f.temporal_wide_layers = (int)d.get_i();
    f.temporal_wide_dilations = d.get_vi();
    f.temporal_wide_long_dilations = d.get_vi();
    f.temporal_wide_long_layers = (int)d.get_i();
    f.temporal_wide_kernel = (int)d.get_i();
    f.temporal_ultra_dim = (int)d.get_i(); f.temporal_ultra_layers = (int)d.get_i();
    f.temporal_ultra_dilations = d.get_vi();
    f.temporal_ultra_kernel = (int)d.get_i();
    f.temporal_ultra_windows = d.get_vi();
    f.deep_hid = (int)d.get_i(); f.deep_extra_layers = (int)d.get_i();
    if (ver >= 7402) {
        f.deep_expand_blocks = (int)d.get_i();
        f.deep_expand_hid = (int)d.get_i();
    }
    if (ver >= 7403) {
        f.deep_expand_arch = d.get_i() == 1 ? "symbiotic" : "gelu";
        f.deep_expand_hex = (int)d.get_i();
    }
    if (ver >= 7404) {
        f.deep_expand_hier_units = (int)d.get_i();
        f.deep_expand_hier_dim = (int)d.get_i();
    }
    f.rich_head_hid = (int)d.get_i(); f.rich_channels = (int)d.get_i();
    f.long_dim = (int)d.get_i();
    f.hidden_dilation = d.get_b(); f.use_bayes_fusion = d.get_b();
    f.fusion_hash_enabled = d.get_b(); f.include_hash_memory = d.get_b();
    f.retrieval_channel_mask = d.get_vf();
    auto& l = c.lb;
    l.dim = (int)d.get_i(); l.n_layers = (int)d.get_i();
    l.n_heads = (int)d.get_i(); l.head_dim = (int)d.get_i();
    l.mlp_hidden = (int)d.get_i(); l.conv_kernel = (int)d.get_i();
    l.chunk = (int)d.get_i(); l.head_hid = (int)d.get_i();
    l.dropout = d.get_d();
    l.long_ctx_layers = (int)d.get_i(); l.long_ctx_mlp_hidden = (int)d.get_i();
    l.long_ctx_decay_bias = d.get_d();
    l.retrieval_inject = d.get_b(); l.retrieval_channels = (int)d.get_i();
    l.retrieval_hist_lags = (int)d.get_i(); l.per_bit_gate = d.get_b();
    l.dilation_residual_layers = (int)d.get_i();
    l.dilation_residual_windows = d.get_vi();
    l.dilation_residual_mlp_hidden = (int)d.get_i();
    l.dilation_retr_film = d.get_b(); l.inblock_dilation = d.get_b();
    l.core_inject = d.get_b(); l.core_inject_dim = (int)d.get_i();
    l.mode = d.get_i() == 0 ? "logits" : "hidden";
    l.retrieval_channel_mask = d.get_vf();
    for (auto* dm : {&c.dm1, &c.dm2}) {
        dm->slots = (int)d.get_i(); dm->key_dim = (int)d.get_i();
        dm->topk = (int)d.get_i(); dm->value_dim = (int)d.get_i();
        dm->chunk = (int)d.get_i(); dm->concept_capacity = (int)d.get_i();
    }
    c.lex.concepts = (int)d.get_i(); c.lex.members = (int)d.get_i();
    c.lex.key_dim = (int)d.get_i(); c.lex.top_concepts = (int)d.get_i();
    c.lex.top_members = (int)d.get_i(); c.lex.chunk = (int)d.get_i();
    c.n_retrieval_channels = (int)d.get_i();
    if (ver >= 7405) c.fusion.deep_expand_thought_dim = (int)d.get_i();
    if (ver >= 7406) {
        c.fusion.concept_field_units = (int)d.get_i();
        c.fusion.concept_field_dim = (int)d.get_i();
    }
    if (ver >= 7407) c.fusion.concept_field_param_backed = (int)d.get_i();
    if (ver >= 7408) c.fusion.deep_expand_superpos_dim = (int)d.get_i();
    if (ver >= 7409) c.fusion.deep_expand_superpos_loop = (int)d.get_i();
    if (ver >= 7410) c.fusion.deep_expand_meta_monitor = (int)d.get_i();
    if (ver >= 7411) c.fusion.deep_expand_reason_gate = (int)d.get_i();
    if (ver >= 7412) c.fusion.deep_expand_freeform_self = (int)d.get_i();
    if (ver >= 7413) c.fusion.deep_expand_logic_templates = (int)d.get_i();
    if (ver >= 7414) c.fusion.deep_expand_sdft_bridge = (int)d.get_i();
    if (ver >= 7415) c.fusion.deep_expand_icl_bridge = (int)d.get_i();
    if (ver >= 7416) c.fusion.deep_expand_multilevel_parse = (int)d.get_i();
    return c;
}

static bool v74_is_buffer_key(const string& n) {
    if (v74_is_concept_buffer_key(n)) return true;
    static const char* suffixes[] = {
        ".slot_used", ".slot_writes", ".slot_protected", ".concept_used",
        ".slot_concept", ".member_targets", ".member_valid", ".collapse_threshold",
        ".unit_valid"
    };
    for (const char* s : suffixes) {
        size_t sl = std::strlen(s);
        if (n.size() >= sl && n.compare(n.size() - sl, sl, s) == 0) return true;
    }
    return false;
}
static int64_t v74_param_count(const std::map<string, Tensor>& W) {
    int64_t total = 0;
    for (auto& kv : W) {
        if (kv.first.rfind("__", 0) == 0) continue;
        if (v74_is_buffer_key(kv.first)) continue;
        total += kv.second.numel();
    }
    return total;
}

static bool raw_file_has_key(const string& path, const string& key) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, RAW_MAGIC, 6) != 0) return false;
    uint32_t n = 0;
    f.read((char*)&n, 4);
    if (!f) return false;
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t nl = 0;
        f.read((char*)&nl, 2);
        if (!f) return false;
        string name(nl, '\0');
        f.read(&name[0], nl);
        uint8_t dt = 0, nd = 0;
        f.read((char*)&dt, 1);
        f.read((char*)&nd, 1);
        vector<int64_t> shape(nd);
        for (int j = 0; j < nd; ++j) f.read((char*)&shape[j], 8);
        int64_t numel = 1;
        for (auto d : shape) numel *= d;
        if (name == key) return true;
        f.seekg((std::streamoff)(numel * (dt == 1 ? 8 : 4)), std::ios::cur);
        if (!f) return false;
    }
    return false;
}

static bool file_is_zip(const string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char m[4] = {0,0,0,0};
    f.read(m, 4);
    return f && m[0] == 'P' && m[1] == 'K';
}

static Checkpoint load_v74_any(const string& path, torch::Device dev) {
    if (file_is_zip(path)) return load_checkpoint_pt(path, dev);
    Cfg dummy;
    std::map<string, Tensor> raw;
    read_raw_file(path, raw, dummy);
    auto it = raw.find("__v74_cfg");
    if (it == raw.end())
        throw std::runtime_error("raw checkpoint has no __v74_cfg (not a v74 adapter checkpoint)");
    Checkpoint ck;
    ck.format = "sscf-bitfirst-unified-v5";
    auto cv = it->second.to(torch::kCPU, torch::kLong).contiguous();
    vector<int64_t> cfgv(cv.data_ptr<int64_t>(), cv.data_ptr<int64_t>() + cv.numel());
    ck.cfg = decode_v74_cfg(cfgv);
    int64_t total = 0;
    for (auto& kv : raw) {
        const string& n = kv.first;
        if (n == "__v74_cfg") continue;
        if (n.rfind("__opt_", 0) == 0 || n == "__opt_step") {
            ck.opt[n] = kv.second.to(dev);
            continue;
        }
        Tensor t = kv.second.to(torch::kFloat32).contiguous().to(dev);
        total += t.numel();
        ck.W[n] = t;
    }
    ck.declared_params = total;
    return ck;
}

struct V74IncConvCache {
    Tensor hist;  // [B, D, R] chronological history of recent inputs
    Tensor idx;   // [kernel] fixed gather positions j*dilation
    int64_t R = 0;
};

struct V74IncGlaCache {
    Tensor S;  // [B, H, Dh, Dh] recurrent state
};

struct V74IncPatchCache {
    Tensor last_ctx;
    bool has_ctx = false;
    int64_t tokens = 0;
};

struct V74IncParseCache {
    Tensor byte_hist;  // [B, 3] previous byte values (lag 1..3)
    Tensor lex_hist;   // [B, 64, 64] cyclic lex feature history
    Tensor sum8;       // [B, 1, 64]
    Tensor sum64;      // [B, 1, 64]
    int64_t ptr = 0;
    int64_t count = 0;
    bool loaded = false;
    Tensor W_parse, b_parse, W_parse_u, gate_raw;
};

struct V74IncrementalCache {
    std::map<string, V74IncConvCache> convs;
    std::map<string, V74IncGlaCache> glas;
    std::map<string, V74IncPatchCache> patches;
    V74IncParseCache parse;
};

struct V74ConceptIndex {
    Tensor cent;     // [Kc,K] scoring dtype centroids (fp32 or autocast lowp)
    Tensor members;  // [Kc,cap] long active-row indices, padded with 0
    Tensor counts;   // [Kc] long valid member counts
    int64_t Kc = 0;
    int64_t cap = 0;
    int64_t base_N = 0;   // active snapshot covered by this index
    int64_t max_count = 0;
};

struct V74Model {
    Config cfg;
    std::map<string, Tensor> W;
    std::map<string, Tensor> opt;
    torch::Device dev;
    bool training = false;
    bool fast_parallel_scan = false;
    bool fast_vector_fusion = false;
    bool fast_bf16 = false;
    bool skip_temporal_wide = false;
    bool skip_temporal_ultra = false;
    bool skip_long_dilation = false;
    bool skip_long_ctx = false;
    bool incremental_generate = true;
    bool approx_concept = false;
    int fast_scan_iters = 4;
    mutable std::map<string, Tensor> bf16_cache;
    mutable std::map<string, std::pair<Tensor, Tensor>> conv_pack_cache;
    mutable std::map<string, V74ConceptIndex> concept_index_cache;
    mutable int64_t concept_cache_active = -1;
    mutable Tensor concept_cache_rows;
    mutable int64_t concept_lp_active = -1;
    mutable int64_t concept_cache_cap = 0;
    mutable int64_t concept_lp_cap = 0;
    mutable at::ScalarType concept_lp_dtype = at::kFloat;
    mutable Tensor concept_wk_lp, concept_dk_lp, concept_mk_lp;
    mutable int64_t concept_cursor_cache = -1;
    mutable std::map<string, bool> zero_gate_cache;
    mutable std::map<string, int64_t> defmem_kvalid_cache;
    mutable std::map<string, int64_t> defmem_concept_cache;
    mutable std::map<string, bool> defmem_sg_cache;
    mutable std::map<string, Tensor> const_tensor_cache;
    mutable std::map<int, Tensor> prefix_mask_cache;
    mutable Tensor retr_rmask_cache;
    mutable float inference_expand_scale = 1.0f;
    int64_t declared_params = 0;

    V74Model(Checkpoint&& ck, torch::Device d)
        : cfg(std::move(ck.cfg)), W(std::move(ck.W)), opt(std::move(ck.opt)),
          dev(d), declared_params(ck.declared_params) {}

    const Tensor& t(const string& n) const {
        auto it = W.find(n);
        if (it == W.end()) throw std::runtime_error("v74 missing weight: " + n);
        return it->second;
    }
    bool has(const string& n) const { return W.find(n) != W.end(); }
    Tensor ln(const Tensor& x, const string& p, float eps = 1e-5f) const {
        return layer_norm_t(x, t(p + ".weight"), t(p + ".bias"), eps);
    }
    Tensor lin(const Tensor& x, const string& p) const {
        return at::linear(x, t(p + ".weight"), t(p + ".bias"));
    }
    Tensor lin_nb(const Tensor& x, const string& p) const {
        return x.matmul(t(p + ".weight").t());
    }
    const Tensor& bf16_weight(const string& p) const {
        auto key = p + ".weight";
        auto it = bf16_cache.find(key);
        if (it != bf16_cache.end()) return it->second;
        auto w = t(key).to(torch::kBFloat16).contiguous();
        auto ins = bf16_cache.emplace(key, w);
        return ins.first->second;
    }
    void clear_bf16_cache() const {
        bf16_cache.clear();
        bool any_non_expand_trainable = false;
        bool keys_trainable = false;
        for (auto& kv : W) {
            if (!kv.second.requires_grad()) continue;
            if (!v74_is_expand_key(kv.first))
                any_non_expand_trainable = true;
            if (kv.first == "definition_lexicon.member_keys")
                keys_trainable = true;
        }
        if (any_non_expand_trainable)
            conv_pack_cache.clear();
        if (keys_trainable || any_non_expand_trainable) {
            concept_index_cache.clear();
            concept_cache_active = -1;
            concept_cache_cap = 0;
            concept_cache_rows = Tensor();
            concept_lp_active = -1;
            concept_lp_cap = 0;
            concept_wk_lp = Tensor(); concept_dk_lp = Tensor(); concept_mk_lp = Tensor();
        }
    }
    void clear_defmem_host_cache() const {
        defmem_kvalid_cache.clear();
        defmem_concept_cache.clear();
        defmem_sg_cache.clear();
    }
    const Tensor& cached_tensor(const string& key,
                                const std::function<Tensor()>& make) const {
        auto it = const_tensor_cache.find(key);
        if (it != const_tensor_cache.end()) return it->second;
        return const_tensor_cache.emplace(key, make()).first->second;
    }
    bool gate_is_zero(const string& key, const Tensor& gate) const {
        auto it = zero_gate_cache.find(key);
        if (it != zero_gate_cache.end()) return it->second;
        bool z = gate.abs().max().item<float>() == 0.0f;
        zero_gate_cache.emplace(key, z);
        return z;
    }
    Tensor lin_bf16_nb(const Tensor& x, const string& p) const {
        if (!fast_bf16) return lin_nb(x, p);
        auto xb = x.to(torch::kBFloat16);
        const auto& wb = bf16_weight(p);
        return torch::matmul(xb, wb.t()).to(x.dtype());
    }
    Tensor lin_bf16(const Tensor& x, const string& p) const {
        if (!fast_bf16) return lin(x, p);
        auto xb = x.to(torch::kBFloat16);
        const auto& wb = bf16_weight(p);
        auto out = torch::matmul(xb, wb.t());
        if (has(p + ".bias"))
            out = out + t(p + ".bias").to(torch::kBFloat16);
        return out.to(x.dtype());
    }
    Tensor drop(const Tensor& x, float p) const {
        if (training && p > 0.0f) return torch::dropout(x, p, true);
        return x;
    }

    Tensor bit_encoder(const Tensor& bits, const string& p) const;
    Tensor dwconv(const Tensor& x, const string& p, int kernel) const;
    Tensor dilated_dwconv(const Tensor& x, const string& p, int kernel,
                          const vector<int>& dils) const;
    const std::pair<Tensor, Tensor>& packed_dilated_dwconv(
        const string& p, const vector<int>& dils, int kernel) const;
    const Tensor& packed_dwconv_mix(const string& p, const vector<int>& dils,
                                    int kernel) const;
    const Tensor& retrieval_rmask() const;
    Tensor swiglu(const Tensor& x, const string& p) const;
    Tensor gla(const Tensor& x, const string& p, int H, int Dh, int chunk) const;
    Tensor multiscale(const Tensor& x, const string& p, int dim,
                      const vector<int>& dils, const vector<int>& windows,
                      int mlp_hidden, int film_dim, const Tensor& context) const;
    Tensor temporal_block(const Tensor& x, const string& p, int kernel,
                          const vector<int>& dils) const;
    Tensor bit_head(const Tensor& h, const string& p, const Tensor& target_bits,
                    const vector<Tensor>* side = nullptr, int only_bit = -1) const;
    Tensor bit_head_one(const Tensor& h, const string& p, const Tensor& target_bits,
                        const vector<Tensor>* side, int b,
                        const Tensor* u_pre = nullptr) const;
    Tensor patch_scale_forward(const Tensor& x, const string& p, int P,
                               int H, int Dh, int chunk) const;

    Tensor bit_core_encode(const Tensor& input_bits) const;
    std::pair<Tensor, Tensor> bit_core_forward(const Tensor& input_bits,
                                               const Tensor& target_bits) const;
    Tensor nt_forward(const Tensor& input_bits) const;
    Tensor bt_forward(const Tensor& input_bits) const;
    Tensor causal_conv_step(const Tensor& x, const string& weight_p,
                            int kernel, int dilation, const string& key,
                            V74IncrementalCache& ic) const;
    Tensor dwconv_step(const Tensor& x, const string& p, int kernel,
                       const string& key, V74IncrementalCache& ic) const;
    Tensor dilated_dwconv_step(const Tensor& x, const string& p, int kernel,
                               const vector<int>& dils, const string& key,
                               V74IncrementalCache& ic) const;
    Tensor gla_step(const Tensor& x, const string& p, int H, int Dh,
                    const string& key, V74IncrementalCache& ic) const;
    Tensor multiscale_step(const Tensor& x, const string& p, int dim,
                           const vector<int>& dils, int mlp_hidden,
                           const string& key, V74IncrementalCache& ic) const;
    Tensor patch_scale_step(const Tensor& x, const string& p, int P,
                            int H, int Dh, const string& key,
                            V74IncrementalCache& ic) const;
    Tensor bit_core_step(const Tensor& input_bits,
                         V74IncrementalCache& ic) const;
    Tensor nt_step(const Tensor& input_bits, V74IncrementalCache& ic) const;
    Tensor bt_step(const Tensor& input_bits, V74IncrementalCache& ic) const;
    Tensor long_branch_step(const Tensor& input_bits,
                            V74IncrementalCache& ic) const;
    Tensor parse_step(const Tensor& input_bits,
                      V74IncrementalCache& ic) const;

    Tensor temporal_features(const Tensor& retr, const Tensor& core_logits,
                             const Tensor& target_prefix, const Tensor& mask,
                             const Tensor& input_bits, const Tensor& u_hidden,
                             const string& attr, int dim, int layers,
                             const vector<int>& dils, int long_layers,
                             const vector<int>& long_dils, int kernel,
                             const vector<int>& windows, bool wide_feat,
                             int only_bit = -1, bool no_retr = false) const;

    Tensor fusion_forward_projected(const Tensor& pc, const Tensor& pn,
                                    const Tensor& pb, const Tensor& target_bits,
                                    const Tensor& core_logits,
                                    const Tensor& retr_logits,
                                    const Tensor& retr_mask,
                                    const Tensor& input_bits,
                                    const Tensor& long_hidden,
                                    const Tensor& thought_state_in = Tensor(),
                                    Tensor* thought_state_out = nullptr,
                                    Tensor* thought_aux_out = nullptr,
                                    const SuperposOut* superpos_in = nullptr,
                                    const Tensor* concept_logits_pre = nullptr,
                                    Tensor* reason_out = nullptr,
                                    int only_bit = -1,
                                    const Tensor* icl_residual_in = nullptr,
                                    const Tensor* parse_residual_in = nullptr,
                                    Tensor* monitor_out = nullptr,
                                    Tensor* meta_g_out = nullptr,
                                    Tensor* pi_out = nullptr) const;

    Tensor defmem_read(const Tensor& h_core, const Tensor& target_bits,
                       const string& p, const DefMemCfg& dc) const;
    Tensor lex_read(const Tensor& h_core, const Tensor& target_bits) const;

    Tensor thought_step(const Tensor& u, const Tensor& state) const;
    Tensor thought_forward_seq(const Tensor& u) const;
    Tensor icl_forward(const Tensor& u, const Tensor& input_bits) const;
    void icl_prepare_kv(const Tensor& u, Tensor& k_cache, Tensor& v_cache) const;
    Tensor icl_cached_last(const Tensor& u_last, const Tensor& bits_full,
                           Tensor& k_cache, Tensor& v_cache, bool append_last) const;
    Tensor parse_forward(const Tensor& input_bits) const;
    int64_t concept_field_ingest_multilevel(const string& text,
                                            int64_t max_lines = 16);
    Tensor member_tail_view(int64_t off, int64_t n, vector<int64_t> sh) const {
        int64_t N = cfg.fusion.concept_field_units;
        int64_t K = cfg.fusion.concept_field_dim;
        int64_t base_off = N * (3 * K + 24) + off;
        auto base = t("definition_lexicon.member_keys").reshape({-1});
        if (base_off + n > base.numel())
            throw std::runtime_error("member_keys tail view out of range");
        return base.narrow(0, base_off, n).view(sh);
    }
    SuperposOut superpos_forward(const Tensor& u, const Tensor& thought_seq,
                                 const Tensor& thought_aux,
                                 const Tensor& input_bits,
                                 const Tensor* concept_intake = nullptr,
                                 const Tensor* monitor_state_in = nullptr,
                                 Tensor* monitor_state_out = nullptr,
                                 bool update_monitor = true,
                                 const Tensor* meta_state_in = nullptr,
                                 Tensor* meta_state_out = nullptr) const;
    SuperposOut superpos_feedback(SuperposOut sp, const Tensor& reason_prev) const;
    vector<std::pair<Tensor, Tensor>> defmem_prepare_single(
        const Tensor& h_core, const string& p, const DefMemCfg& dc) const;
    vector<std::pair<Tensor, Tensor>> lex_prepare_single(const Tensor& h_core) const;
    vector<std::pair<Tensor, Tensor>> prepare_generation_reads(const Tensor& h_core) const;
    Tensor eval_read_components(const vector<std::pair<Tensor, Tensor>>& comps,
                                const Tensor& prefix_bits) const;

    int64_t defmem_evict_unprotected_slots(const string& p, const DefMemCfg& dc,
                                           int64_t count, int64_t max_writes = -1);
    int64_t defmem_evict_unprotected_concept(const string& p, const DefMemCfg& dc);
    int64_t defmem_write_entries(const string& p, const DefMemCfg& dc,
                                 const Tensor& h_core, const Tensor& targets,
                                 float target_strength = 4.0f, float eta = 1.0f,
                                 int64_t max_entries = -1, bool protect = false,
                                 int64_t concept_id = -1,
                                 const string& policy = "evict_unprotected");
    std::pair<int64_t, int64_t> defmem_write_definition_sequence(
        const string& p, const DefMemCfg& dc, const Tensor& h_core,
        const Tensor& targets, bool protect = true,
        float target_strength = 4.0f, float eta = 1.0f,
        int64_t concept_id = -1, const string& policy = "evict_unprotected",
        bool evict_unprotected_concept = false);
    std::pair<vector<int64_t>, int64_t> lex_write_full_definition(
        const Tensor& h_core, const Tensor& targets,
        const string& policy = "reject", int64_t max_concepts = -1);
    vector<Tensor> byte_hex_features(const Tensor& input_bits,
                                     const Tensor& prefix, int bit) const;
    Tensor hier_read(const Tensor& u) const;
    bool concept_param_backed() const { return cfg.fusion.concept_field_param_backed != 0; }
    Tensor concept_row_view() const {
        auto base = t("definition_lexicon.member_keys").reshape({-1});
        int64_t N = cfg.fusion.concept_field_units;
        int64_t K = cfg.fusion.concept_field_dim;
        int64_t rw = 3 * K + 24;
        if (N <= 0 || K <= 0 || N * rw > base.numel())
            throw std::runtime_error("invalid param-backed concept field layout");
        return base.narrow(0, 0, N * rw).view({N, rw});
    }
    Tensor concept_read(const Tensor& u) const;
    mutable vector<uint8_t> pf_occ;
    mutable vector<float> pf_keys;
    mutable int64_t pf_cached_cursor = -1;
    int64_t concept_field_append(const vector<string>& lines, size_t& pos,
                                 int64_t max_n);
    int64_t concept_field_apply_rows(int64_t count, const vector<float>& rows);
    int64_t concept_field_cursor() const;
    int64_t concept_field_used() const;
    vector<uint8_t> generate_bytes(const vector<uint8_t>& prompt,
                                   const V74GenOpts& gopt) const;
    std::pair<Tensor, Tensor> long_branch_forward(const Tensor& input_bits,
                                                  const Tensor& target_bits,
                                                  const Tensor& retr_logits,
                                                  const Tensor& retr_mask) const;
    std::pair<Tensor, Tensor> forward_components(const Tensor& input_bits,
                                                 const Tensor& target_bits,
                                                 const Tensor& retr_logits,
                                                 const Tensor& retr_mask,
                                                 Tensor* thought_aux_out = nullptr,
                                                 Tensor* thought_state_out = nullptr,
                                                 Tensor* reason_out = nullptr,
                                                 Tensor* monitor_out = nullptr,
                                                 Tensor* meta_g_out = nullptr,
                                                 Tensor* pi_out = nullptr) const;
    Tensor forward_bits(const Tensor& input_bits, const Tensor& target_bits,
                        const Tensor& retr_logits = Tensor(),
                        const Tensor& retr_mask = Tensor()) const {
        return forward_components(input_bits, target_bits, retr_logits,
                                  retr_mask).first;
    }
};

static void save_v74_raw(const string& path, const V74Model& model,
                         const AdamW* opt) {
    std::map<string, Tensor> snap = model.W;
    auto cfgt = torch::tensor(encode_v74_cfg(model.cfg),
                              torch::TensorOptions().dtype(torch::kInt64));
    snap["__v74_cfg"] = cfgt;
    for (auto& kv : model.opt) snap[kv.first] = kv.second;
    if (opt) opt->save_to_map(snap);
    write_raw_file(path, snap);
}

static c10::impl::GenericDict v74_gdict() {
    return c10::impl::GenericDict(c10::StringType::get(), c10::AnyType::get());
}
static IValue v74_ilist(const vector<int>& v) {
    vector<int64_t> a(v.begin(), v.end());
    return IValue(a);
}
static IValue v74_flist(const vector<float>& v) {
    vector<double> a(v.begin(), v.end());
    return IValue(a);
}
static IValue v74_config_to_ivalue(const Config& c) {
    auto root = v74_gdict();
    auto put_i = [&](const char* k, int64_t v) { root.insert(k, IValue(v)); };
    auto put_b = [&](const char* k, bool v) { root.insert(k, IValue(v)); };
    auto put_f = [&](const char* k, double v) { root.insert(k, IValue(v)); };
    auto put_s = [&](const char* k, const string& v) { root.insert(k, IValue(v)); };
    auto put_il = [&](const char* k, const vector<int>& v) { root.insert(k, v74_ilist(v)); };
    auto put_fl = [&](const char* k, const vector<float>& v) { root.insert(k, v74_flist(v)); };
    put_s("architecture", "bitfirst_unified_gla_v5_symbiotic_300m_distributed");
    auto cc = v74_gdict();
    cc.insert("d_model", IValue((int64_t)c.core.d_model));
    cc.insert("n_layers", IValue((int64_t)c.core.n_layers));
    cc.insert("n_heads", IValue((int64_t)c.core.n_heads));
    cc.insert("head_dim", IValue((int64_t)c.core.head_dim));
    cc.insert("mlp_hidden", IValue((int64_t)c.core.mlp_hidden));
    cc.insert("conv_kernel", IValue((int64_t)c.core.conv_kernel));
    cc.insert("head_hid", IValue((int64_t)c.core.head_hid));
    cc.insert("chunk", IValue((int64_t)c.core.chunk));
    cc.insert("hash_buckets", IValue((int64_t)0));
    cc.insert("long_mem_buckets", IValue((int64_t)0));
    cc.insert("use_frontier", IValue(c.core.use_frontier));
    cc.insert("core_dilation_residual", IValue(c.core.core_dilation_residual));
    cc.insert("core_dilation_mode", IValue(c.core.core_dilation_mode));
    root.insert("core_config", IValue(cc));
    auto nc = v74_gdict();
    nc.insert("d_model", IValue((int64_t)c.nt.d_model));
    nc.insert("n_layers", IValue((int64_t)c.nt.n_layers));
    nc.insert("n_heads", IValue((int64_t)c.nt.n_heads));
    nc.insert("head_dim", IValue((int64_t)c.nt.head_dim));
    nc.insert("mlp_hidden", IValue((int64_t)c.nt.mlp_hidden));
    nc.insert("conv_kernel", IValue((int64_t)c.nt.conv_kernel));
    nc.insert("patch_sizes", v74_ilist(c.nt.patch_sizes));
    nc.insert("chunk", IValue((int64_t)c.nt.chunk));
    nc.insert("hash_buckets", IValue((int64_t)0));
    nc.insert("use_frontier", IValue(c.nt.use_frontier));
    root.insert("notokenlm_config", IValue(nc));
    auto bc = v74_gdict();
    bc.insert("d_model", IValue((int64_t)c.bt.d_model));
    bc.insert("n_layers", IValue((int64_t)c.bt.n_layers));
    bc.insert("n_heads", IValue((int64_t)c.bt.n_heads));
    bc.insert("head_dim", IValue((int64_t)c.bt.head_dim));
    bc.insert("mlp_hidden", IValue((int64_t)c.bt.mlp_hidden));
    bc.insert("conv_kernel", IValue((int64_t)c.bt.conv_kernel));
    bc.insert("dilations", v74_ilist(c.bt.dilations));
    bc.insert("patch_size", IValue((int64_t)c.bt.patch_size));
    bc.insert("chunk", IValue((int64_t)c.bt.chunk));
    bc.insert("hash_buckets", IValue((int64_t)0));
    bc.insert("use_frontier", IValue(c.bt.use_frontier));
    root.insert("bytelm_config", IValue(bc));
    const auto& f = c.fusion;
    put_i("fusion_hid", f.hid);
    put_i("n_retrieval_channels", c.n_retrieval_channels);
    put_i("fusion_hash_buckets", 9100000);
    put_i("fusion_hash_dim", 8);
    put_il("fusion_hash_offsets", {0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15});
    put_i("fusion_hash_views", 4);
    put_b("use_bayes_fusion", f.use_bayes_fusion);
    put_fl("retrieval_channel_mask", f.retrieval_channel_mask);
    put_b("fusion_hash_enabled", f.fusion_hash_enabled);
    put_b("include_hash_memory", f.include_hash_memory);
    put_i("fusion_wide_hid", f.wide_hid);
    put_i("fusion_temporal_dim", f.temporal_dim);
    put_i("fusion_temporal_layers", f.temporal_layers);
    put_il("fusion_temporal_dilations", f.temporal_dilations);
    put_i("fusion_temporal_kernel", f.temporal_kernel);
    put_il("fusion_temporal_long_dilations", f.temporal_long_dilations);
    put_i("fusion_temporal_long_layers", f.temporal_long_layers);
    put_i("fusion_temporal_wide_dim", f.temporal_wide_dim);
    put_i("fusion_temporal_wide_layers", f.temporal_wide_layers);
    put_il("fusion_temporal_wide_dilations", f.temporal_wide_dilations);
    put_il("fusion_temporal_wide_long_dilations", f.temporal_wide_long_dilations);
    put_i("fusion_temporal_wide_long_layers", f.temporal_wide_long_layers);
    put_i("fusion_temporal_wide_kernel", f.temporal_wide_kernel);
    put_i("fusion_temporal_ultra_dim", f.temporal_ultra_dim);
    put_i("fusion_temporal_ultra_layers", f.temporal_ultra_layers);
    put_il("fusion_temporal_ultra_dilations", f.temporal_ultra_dilations);
    put_i("fusion_temporal_ultra_kernel", f.temporal_ultra_kernel);
    put_il("fusion_temporal_ultra_windows", f.temporal_ultra_windows);
    put_i("fusion_deep_hid", f.deep_hid);
    put_i("fusion_deep_extra_layers", f.deep_extra_layers);
    put_i("fusion_deep_expand_blocks", f.deep_expand_blocks);
    put_i("fusion_deep_expand_hid", f.deep_expand_hid);
    put_s("fusion_deep_expand_arch", f.deep_expand_arch);
    put_i("fusion_deep_expand_hex", f.deep_expand_hex);
    put_i("fusion_deep_expand_hier_units", f.deep_expand_hier_units);
    put_i("fusion_deep_expand_hier_dim", f.deep_expand_hier_dim);
    put_i("fusion_deep_expand_thought_dim", f.deep_expand_thought_dim);
    put_i("fusion_deep_expand_superpos_dim", f.deep_expand_superpos_dim);
    put_i("fusion_deep_expand_superpos_loop", f.deep_expand_superpos_loop);
    put_i("fusion_deep_expand_meta_monitor", f.deep_expand_meta_monitor);
    put_i("fusion_deep_expand_reason_gate", f.deep_expand_reason_gate);
    put_i("fusion_deep_expand_freeform_self", f.deep_expand_freeform_self);
    put_i("fusion_deep_expand_logic_templates", f.deep_expand_logic_templates);
    put_i("fusion_deep_expand_sdft_bridge", f.deep_expand_sdft_bridge);
    put_i("fusion_deep_expand_icl_bridge", f.deep_expand_icl_bridge);
    put_i("fusion_deep_expand_multilevel_parse", f.deep_expand_multilevel_parse);
    put_i("fusion_concept_field_units", f.concept_field_units);
    put_i("fusion_concept_field_dim", f.concept_field_dim);
    put_i("fusion_concept_field_param_backed", f.concept_field_param_backed);
    put_i("fusion_rich_head_hid", f.rich_head_hid);
    put_i("fusion_rich_channels", f.rich_channels);
    const auto& l = c.lb;
    put_i("long_branch_dim", l.dim);
    put_i("long_branch_layers", l.n_layers);
    put_i("long_branch_heads", l.n_heads);
    put_i("long_branch_head_dim", l.head_dim);
    put_i("long_branch_mlp_hidden", l.mlp_hidden);
    put_i("long_branch_conv_kernel", l.conv_kernel);
    put_i("long_branch_chunk", l.chunk);
    put_b("long_branch_use_frontier", false);
    put_f("long_branch_gate_init", 0.1);
    put_s("long_branch_mode", l.mode);
    put_i("long_branch_head_hid", l.head_hid);
    put_f("long_branch_dropout", l.dropout);
    put_i("long_branch_long_ctx_layers", l.long_ctx_layers);
    put_i("long_branch_long_ctx_mlp_hidden", l.long_ctx_mlp_hidden);
    put_f("long_branch_long_ctx_decay_bias", l.long_ctx_decay_bias);
    put_b("long_branch_retrieval_inject", l.retrieval_inject);
    put_b("long_branch_fuse_hidden",
          f.long_dim > 0 && l.dim > 0 && l.mode == "logits");
    put_i("long_branch_retrieval_hist_lags", l.retrieval_hist_lags);
    put_b("long_branch_per_bit_gate", l.per_bit_gate);
    put_i("long_branch_dilation_residual_layers", l.dilation_residual_layers);
    put_il("long_branch_dilation_residual_windows", l.dilation_residual_windows);
    put_i("long_branch_dilation_residual_mlp_hidden", l.dilation_residual_mlp_hidden);
    put_b("long_branch_dilation_retr_film", l.dilation_retr_film);
    put_b("long_branch_inblock_dilation", l.inblock_dilation);
    put_b("fusion_hidden_dilation", f.hidden_dilation);
    put_b("long_branch_core_inject", l.core_inject);
    put_i("lora_rank", 0);
    put_f("lora_alpha", 1.0);
    put_s("lora_targets", "long_branch.blocks,long_branch.long_blocks,bit_core.blocks,fusion");
    put_i("definition_memory_slots", c.dm1.slots);
    put_i("definition_memory_key_dim", c.dm1.key_dim);
    put_i("definition_memory_topk", c.dm1.topk);
    put_i("definition_memory_value_dim", c.dm1.value_dim);
    put_i("definition_memory_chunk", c.dm1.chunk);
    put_i("definition_memory2_slots", c.dm2.slots);
    put_i("definition_memory2_key_dim", c.dm2.key_dim);
    put_i("definition_memory2_topk", c.dm2.topk);
    put_i("definition_memory2_value_dim", c.dm2.value_dim);
    put_i("definition_memory2_chunk", c.dm2.chunk);
    put_i("definition_memory_concept_capacity", c.dm1.concept_capacity);
    put_i("definition_memory2_concept_capacity", c.dm2.concept_capacity);
    put_i("definition_lexicon_concepts", c.lex.concepts);
    put_i("definition_lexicon_members", c.lex.members);
    put_i("definition_lexicon_key_dim", c.lex.key_dim);
    put_i("definition_lexicon_top_concepts", c.lex.top_concepts);
    put_i("definition_lexicon_top_members", c.lex.top_members);
    put_i("definition_lexicon_chunk", c.lex.chunk);
    return IValue(root);
}

struct V74EagerPickle {
    vector<char> buf;
    vector<Tensor> tensors;
    void raw_bytes(const void* p, size_t n) {
        const char* b = (const char*)p;
        buf.insert(buf.end(), b, b + n);
    }
    void op(char c) { buf.push_back(c); }
    void cstr(const string& s) { raw_bytes(s.data(), s.size()); op('\n'); }
    void global(const char* mod, const char* name) { op('c'); cstr(mod); cstr(name); }
    void binunicode(const string& s) {
        op('X');
        uint32_t n = (uint32_t)s.size();
        raw_bytes(&n, 4);
        raw_bytes(s.data(), s.size());
    }
    void op_int(int64_t v) {
        if (v >= 0 && v <= 255) {
            op('K'); uint8_t b = (uint8_t)v; raw_bytes(&b, 1);
        } else if (v >= -2147483648LL && v <= 2147483647LL) {
            op('J'); int32_t b = (int32_t)v; raw_bytes(&b, 4);
        } else {
            op('\x8a');
            vector<uint8_t> bytes;
            uint64_t u = (uint64_t)v;
            if (v >= 0) {
                while (u) { bytes.push_back((uint8_t)(u & 0xff)); u >>= 8; }
            } else {
                int64_t x = v;
                while (!(x == 0 || x == -1)) {
                    bytes.push_back((uint8_t)(x & 0xff));
                    x >>= 8;
                }
                if (bytes.empty() || (bytes.back() & 0x80) == 0) bytes.push_back(0xff);
            }
            uint8_t n = (uint8_t)bytes.size();
            raw_bytes(&n, 1);
            raw_bytes(bytes.data(), bytes.size());
        }
    }
    void op_double(double d) {
        op('G');
        uint64_t u = 0;
        std::memcpy(&u, &d, 8);
        for (int i = 0; i < 8; ++i) op((char)((u >> (56 - 8 * i)) & 0xff));
    }
    void op_list_begin() { op(']'); }
    void op_list_items(const vector<IValue>& items) {
        if (items.empty()) return;
        op('(');
        for (auto& e : items) write_value(e);
        op('e');
    }
    void write_tensor_placeholder() {}
    void write_tensor(const Tensor& tin) {
        Tensor t = tin.detach().to(torch::kCPU).contiguous();
        auto st = t.scalar_type();
        const char* storage_cls = "FloatStorage";
        if (st == torch::kFloat64) storage_cls = "DoubleStorage";
        else if (st == torch::kInt64) storage_cls = "LongStorage";
        else if (st == torch::kInt32) storage_cls = "IntStorage";
        else if (st == torch::kBool) storage_cls = "BoolStorage";
        else if (st == torch::kUInt8) storage_cls = "ByteStorage";
        else if (st != torch::kFloat32) {
            t = t.to(torch::kFloat32);
            st = torch::kFloat32;
        }
        int64_t sid = (int64_t)tensors.size();
        tensors.push_back(t);
        global("torch._utils", "_rebuild_tensor_v2");
        op('(');
        op('(');
        binunicode("storage");
        global("torch", storage_cls);
        binunicode(std::to_string(sid));
        binunicode("cpu");
        op_int(t.numel());
        op('t');
        op('Q');
        op_int(0);
        auto shape = t.sizes();
        if (shape.size() == 0) op(')');
        else {
            op('(');
            for (auto d : shape) op_int(d);
            op('t');
        }
        auto stride = t.strides();
        if (stride.size() == 0) op(')');
        else {
            op('(');
            for (auto s : stride) op_int(s);
            op('t');
        }
        op('\x89');
        global("collections", "OrderedDict");
        op(')');
        op('R');
        op('t');
        op('R');
    }
    void write_value(const IValue& v) {
        if (v.isNone()) { op('N'); return; }
        if (v.isBool()) { op(v.toBool() ? '\x88' : '\x89'); return; }
        if (v.isInt()) { op_int(v.toInt()); return; }
        if (v.isDouble()) { op_double(v.toDouble()); return; }
        if (v.isString()) { binunicode(string(v.toStringRef())); return; }
        if (v.isTensor()) { write_tensor(v.toTensor()); return; }
        if (v.isTuple()) {
            auto& el = v.toTuple()->elements();
            if (el.empty()) { op(')'); return; }
            op('(');
            for (auto& e : el) write_value(e);
            op('t');
            return;
        }
        if (v.isGenericDict()) {
            op('}');
            auto d = v.toGenericDict();
            bool any = false;
            for (const auto& kv : d) {
                if (!any) { op('('); any = true; }
                write_value(kv.key());
                write_value(kv.value());
            }
            if (any) op('u');
            return;
        }
        if (v.isIntList()) {
            op_list_begin();
            vector<IValue> items;
            for (auto x : v.toIntList()) items.push_back(IValue(x));
            op_list_items(items);
            return;
        }
        if (v.isDoubleList()) {
            op_list_begin();
            vector<IValue> items;
            for (auto x : v.toDoubleList()) items.push_back(IValue(x));
            op_list_items(items);
            return;
        }
        if (v.isBoolList()) {
            op_list_begin();
            vector<IValue> items;
            for (auto x : v.toBoolList()) items.push_back(IValue(x));
            op_list_items(items);
            return;
        }
        if (v.isTensorList()) {
            op_list_begin();
            vector<IValue> items;
            for (auto x : v.toTensorList()) items.push_back(IValue(x));
            op_list_items(items);
            return;
        }
        if (v.isList()) {
            op_list_begin();
            vector<IValue> items;
            for (auto x : v.toList()) items.push_back(x);
            op_list_items(items);
            return;
        }
        throw std::runtime_error("v74 pickle: unsupported IValue type");
    }
};

static void save_v74_pt(const string& path, const V74Model& model, bool include_opt) {
    auto root = v74_gdict();
    root.insert("format", IValue(string("sscf-bitfirst-unified-v5")));
    root.insert("config", v74_config_to_ivalue(model.cfg));
    auto wd = v74_gdict();
    auto extw = v74_gdict();
    bool any_extw = false;
    for (auto& kv : model.W) {
        if (kv.first.rfind("__", 0) == 0) continue;
        Tensor t = kv.second.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        if (v74_is_expand_key(kv.first)) {
            extw.insert(kv.first, IValue(t));
            any_extw = true;
        } else {
            wd.insert(kv.first, IValue(t));
        }
    }
    root.insert("weights", IValue(wd));
    bool any_ext = any_extw;
    auto ext = v74_gdict();
    ext.insert("version", IValue((int64_t)1));
    ext.insert("expand_arch", IValue(model.cfg.fusion.deep_expand_arch));
    ext.insert("expand_hex", IValue((int64_t)model.cfg.fusion.deep_expand_hex));
    if (any_extw) ext.insert("weights", IValue(extw));
    if (include_opt && !model.opt.empty()) {
        auto od = v74_gdict();
        for (auto& kv : model.opt) {
            od.insert(kv.first, IValue(kv.second.detach().to(torch::kCPU).contiguous()));
        }
        ext.insert("opt", IValue(od));
        any_ext = true;
    }
    if (any_ext) root.insert("cpp_extension", IValue(ext));
    auto meta = v74_gdict();
    meta.insert("eval_units", IValue(string("bits_per_byte")));
    auto ep = v74_gdict();
    ep.insert("online_bayes", IValue(true));
    ep.insert("bayes_prior_full", IValue(100.0));
    ep.insert("bayes_alpha", IValue(0.4));
    ep.insert("bayes_gamma", IValue(1.0));
    ep.insert("online_residual", IValue(true));
    ep.insert("online_residual_lr", IValue(0.025));
    ep.insert("online_residual_buckets", IValue((int64_t)5));
    ep.insert("online_residual_extra_channels", IValue(std::vector<int64_t>{6, 43, 45}));
    ep.insert("online_residual_base_lr_mult", IValue(0.0));
    ep.insert("online_residual_bias_lr_mult", IValue(1.25));
    ep.insert("online_residual_grad_decay", IValue(0.995));
    meta.insert("eval_postprocess", IValue(ep));
    auto cx = v74_gdict();
    cx.insert("engine", IValue(string("bitfirst_unified.c")));
    cx.insert("params", IValue(v74_param_count(model.W)));
    cx.insert("tensor_numel", IValue(model.declared_params));
    cx.insert("expand_blocks", IValue((int64_t)model.cfg.fusion.deep_expand_blocks));
    cx.insert("expand_arch", IValue(model.cfg.fusion.deep_expand_arch));
    cx.insert("expand_hex", IValue((int64_t)model.cfg.fusion.deep_expand_hex));
    meta.insert("cpp_export", IValue(cx));
    root.insert("meta", IValue(meta));
    V74EagerPickle pw;
    pw.op('\x80');
    pw.op('\x02');
    pw.write_value(IValue(root));
    pw.op('.');
    caffe2::serialize::PyTorchStreamWriter writer(path);
    writer.writeRecord("data.pkl", pw.buf.data(), pw.buf.size());
    writer.writeRecord(".format_version", "1", 1);
    writer.writeRecord(".storage_alignment", "64", 2);
    writer.writeRecord("byteorder", "little", 6);
    for (size_t i = 0; i < pw.tensors.size(); ++i) {
        const auto& t = pw.tensors[i];
        size_t nb = (size_t)t.numel() * (size_t)t.element_size();
        writer.writeRecord("data/" + std::to_string(i), t.data_ptr(), nb);
    }
    writer.writeRecord("version", "3\n", 2);
    writer.writeEndOfFile();
}

Tensor V74Model::bit_encoder(const Tensor& bits, const string& p) const {
    auto x = torch::gelu(lin(bits.to(torch::kFloat32), p + ".0"));
    x = lin(x, p + ".2");
    return ln(x, p + ".3");
}

Tensor V74Model::dwconv(const Tensor& x, const string& p, int kernel) const {
    int B = x.size(0), T = x.size(1), D = x.size(2);
    auto xt = x.transpose(1, 2).contiguous();
    if (kernel > 1) {
        auto z = torch::zeros({B, D, kernel - 1}, xt.options());
        xt = torch::cat({z, xt}, 2);
    }
    static const int64_t s1[1] = {1}, s0[1] = {0};
    auto cv = torch::conv1d(xt, t(p + ".conv.weight"), t(p + ".conv.bias"),
                            at::IntArrayRef(s1, 1), at::IntArrayRef(s0, 1),
                            at::IntArrayRef(s1, 1), D);
    auto y = torch::silu(cv.slice(2, 0, T).transpose(1, 2).contiguous());
    auto vg = lin_nb(x, p + ".proj");
    auto parts = vg.chunk(2, -1);
    return (parts[0] + y) * torch::sigmoid(parts[1]);
}

const std::pair<Tensor, Tensor>& V74Model::packed_dilated_dwconv(
    const string& p, const vector<int>& dils, int kernel) const {
    string key = p + "|k" + std::to_string(kernel) + "|d";
    for (int d : dils) key += "," + std::to_string(d);
    auto it = conv_pack_cache.find(key);
    if (it != conv_pack_cache.end()) return it->second;
    int D = (int)t(p + ".convs.0.weight").size(0);
    int nd = (int)dils.size();
    const int Kcap = 16;
    auto w0 = t(p + ".convs.0.weight").to(torch::kCPU, torch::kFloat32).contiguous();
    int kk = (int)w0.size(2);
    vector<float> wp((size_t)D * (size_t)nd * (size_t)Kcap, 0.0f);
    vector<float> bp((size_t)D * (size_t)nd, 0.0f);
    for (int i = 0; i < nd; ++i) {
        string cp = p + ".convs." + std::to_string(i);
        auto wi = t(cp + ".weight").to(torch::kCPU, torch::kFloat32).contiguous();
        auto bi = t(cp + ".bias").to(torch::kCPU, torch::kFloat32).contiguous();
        const float* wip = wi.data_ptr<float>();
        const float* bip = bi.data_ptr<float>();
        int d = dils[(size_t)i];
        for (int j = 0; j < kk; ++j) {
            int lag = (kk - 1 - j) * d;
            if (lag >= Kcap) continue;
            int pos = Kcap - 1 - lag;
            for (int ch = 0; ch < D; ++ch)
                wp[((size_t)ch * (size_t)nd + (size_t)i) * (size_t)Kcap +
                   (size_t)pos] = wip[(size_t)ch * (size_t)kk + (size_t)j];
        }
        for (int ch = 0; ch < D; ++ch)
            bp[(size_t)ch * (size_t)nd + (size_t)i] = bip[ch];
    }
    auto opts_cpu = torch::TensorOptions().dtype(torch::kFloat32);
    auto wpt = torch::from_blob(wp.data(), {(int64_t)D * nd, 1, Kcap}, opts_cpu)
                   .clone().to(dev);
    auto bpt = torch::from_blob(bp.data(), {(int64_t)D * nd}, opts_cpu)
                   .clone().to(dev);
    return conv_pack_cache.emplace(key, std::make_pair(wpt, bpt)).first->second;
}

const Tensor& V74Model::packed_dwconv_mix(const string& p,
                                          const vector<int>& dils,
                                          int kernel) const {
    string key = "dwmix|" + p + "|k" + std::to_string(kernel) + "|d";
    for (int d : dils) key += "," + std::to_string(d);
    auto it = conv_pack_cache.find(key);
    if (it != conv_pack_cache.end()) return it->second.first;
    int D = (int)t(p + ".convs.0.weight").size(0);
    int nd = (int)dils.size();
    auto Wt = t(p + ".mix.weight").to(torch::kCPU, torch::kFloat32).contiguous();
    int64_t O = Wt.size(0);
    int64_t F = Wt.size(1);
    if (F != (int64_t)D * nd)
        throw std::runtime_error("dilated_dwconv mix width mismatch");
    const float* wp = Wt.data_ptr<float>();
    vector<float> wr((size_t)O * (size_t)F);
    for (int64_t r = 0; r < O; ++r) {
        for (int dch = 0; dch < D; ++dch) {
            for (int i = 0; i < nd; ++i) {
                int64_t packed_col = (int64_t)dch * nd + i;
                int64_t orig_col = (int64_t)i * D + dch;
                wr[(size_t)r * (size_t)F + (size_t)packed_col] =
                    wp[(size_t)r * (size_t)F + (size_t)orig_col];
            }
        }
    }
    auto opts_cpu = torch::TensorOptions().dtype(torch::kFloat32);
    auto wrt = torch::from_blob(wr.data(), {O, F}, opts_cpu).clone().to(dev);
    return conv_pack_cache.emplace(key, std::make_pair(wrt, Tensor())).first->second.first;
}

const Tensor& V74Model::retrieval_rmask() const {
    if (!retr_rmask_cache.defined()) {
        auto cpu = torch::tensor(cfg.fusion.retrieval_channel_mask,
                                 torch::TensorOptions().dtype(torch::kFloat32));
        retr_rmask_cache = cpu.clone().to(dev);
    }
    return retr_rmask_cache;
}

Tensor V74Model::dilated_dwconv(const Tensor& x, const string& p, int kernel,
                                const vector<int>& dils) const {
    int B = x.size(0), T = x.size(1), D = x.size(2);
    auto xt = x.transpose(1, 2).contiguous();
    vector<Tensor> outs;
    static const int64_t s1[1] = {1}, s0[1] = {0};
    // For short sequences (decode / single-byte temporal features), pack all
    // dilations into one grouped depthwise conv with a 16-tap causal window.
    // Taps with lag >= 16 are zero for T <= 16; this replaces dozens of tiny
    // padded conv launches with one op.
    if (T <= 16 && kernel >= 1) {
        const int Kcap = 16;
        int nd = (int)dils.size();
        auto pk = packed_dilated_dwconv(p, dils, kernel);
        auto xpad = torch::cat(
            {torch::zeros({B, D, Kcap - 1}, xt.options()), xt}, 2);
        auto cv = torch::conv1d(
            xpad, pk.first, pk.second, at::IntArrayRef(s1, 1),
            at::IntArrayRef(s0, 1), at::IntArrayRef(s1, 1), D);
        auto y = torch::silu(cv).transpose(1, 2).contiguous();
        auto& mixw = packed_dwconv_mix(p, dils, kernel);
        auto vg = y.matmul(mixw.t());
        auto parts = vg.chunk(2, -1);
        return parts[0] * torch::sigmoid(parts[1]);
    }
    for (int i = 0; i < (int)dils.size(); ++i) {
        int d = dils[i];
        auto h = xt;
        int pad = (kernel - 1) * d;
        if (pad > 0) {
            auto z = torch::zeros({B, D, pad}, xt.options());
            h = torch::cat({z, h}, 2);
        }
        int64_t dil = d;
        auto cv = torch::conv1d(
            h, t(p + ".convs." + std::to_string(i) + ".weight"),
            t(p + ".convs." + std::to_string(i) + ".bias"),
            at::IntArrayRef(s1, 1), at::IntArrayRef(s0, 1),
            at::IntArrayRef(&dil, 1), D);
        auto y = torch::silu(cv.slice(2, 0, T)).transpose(1, 2).contiguous();
        outs.push_back(y);
    }
    auto y = torch::cat(outs, -1);
    auto vg = lin_nb(y, p + ".mix");
    auto parts = vg.chunk(2, -1);
    return parts[0] * torch::sigmoid(parts[1]);
}

Tensor V74Model::swiglu(const Tensor& x, const string& p) const {
    auto v = lin_nb(x, p + ".w13");
    auto parts = v.chunk(2, -1);
    return lin_nb(torch::silu(parts[0]) * parts[1], p + ".w2");
}

Tensor V74Model::gla(const Tensor& x, const string& p, int H, int Dh, int chunk) const {
    int B = x.size(0), T = x.size(1);
    int inner = H * Dh;
    auto qkv = lin_nb(x, p + ".qkv").reshape({B, T, 3, H, Dh});
    auto q = qkv.select(2, 0).transpose(1, 2) * (1.0f / std::sqrt((float)Dh));
    auto k = qkv.select(2, 1).transpose(1, 2);
    auto v = qkv.select(2, 2).transpose(1, 2);
    auto raw = lin(x, p + ".decay_proj").transpose(1, 2);
    auto log_decay = -torch::softplus(raw).clamp_min(5e-5f).clamp_max(8.0f);
    auto qf = q.to(torch::kFloat32), kf = k.to(torch::kFloat32), vf = v.to(torch::kFloat32);
    auto gf = log_decay.to(torch::kFloat32);
    Tensor S = torch::zeros({B, H, Dh, Dh}, qf.options());
    vector<Tensor> outs;
    int C = std::max(1, chunk);
    for (int s = 0; s < T; s += C) {
        int e = std::min(T, s + C);
        int L = e - s;
        auto qc = qf.slice(2, s, e), kc = kf.slice(2, s, e);
        auto vc = vf.slice(2, s, e), gc = gf.slice(2, s, e);
        auto G = gc.cumsum(-1);
        auto diff = G.unsqueeze(-1) - G.unsqueeze(-2);
        auto ar = torch::arange(L, qf.options().dtype(torch::kLong));
        auto mask = (ar.unsqueeze(1) >= ar.unsqueeze(0)).to(qf.dtype())
                        .reshape({1, 1, L, L});
        auto W = torch::exp(diff.clamp_max(0.0f)) * mask;
        auto A = torch::matmul(qc, kc.transpose(-1, -2)) * W;
        auto intra = torch::matmul(A, vc);
        auto cross = torch::matmul(qc, S) * torch::exp(G).unsqueeze(-1);
        outs.push_back(intra + cross);
        auto glast = G.select(2, L - 1);
        auto scale = torch::exp((glast.unsqueeze(-1) - G).clamp_max(0.0f));
        auto k_scaled = kc * scale.unsqueeze(-1);
        S = S * torch::exp(glast).reshape({B, H, 1, 1}) +
            torch::matmul(k_scaled.transpose(-1, -2), vc);
    }
    auto y = torch::cat(outs, 2).transpose(1, 2).contiguous().reshape({B, T, inner});
    y = y * torch::sigmoid(lin_nb(x, p + ".out_gate"));
    return lin_nb(y, p + ".out_proj");
}

Tensor V74Model::multiscale(const Tensor& x, const string& p, int dim,
                            const vector<int>& dils, const vector<int>& windows,
                            int mlp_hidden, int film_dim, const Tensor& context) const {
    int B = x.size(0), T = x.size(1);
    auto xn = ln(x, p + ".norm");
    auto xt = xn.transpose(1, 2).contiguous();
    static const int64_t s1[1] = {1}, s0[1] = {0};
    Tensor mod;
    if (film_dim > 0 && context.defined()) mod = lin(context, p + ".film");
    Tensor acc;
    bool first = true;
    for (int i = 0; i < (int)dils.size(); ++i) {
        int d = dils[i];
        int pad = 2 * d;
        auto h = xt;
        if (pad > 0) {
            auto z = torch::zeros({B, dim, pad}, xt.options());
            h = torch::cat({z, h}, 2);
        }
        int64_t dil = d;
        auto cv = torch::conv1d(
            h, t(p + ".convs." + std::to_string(i) + ".weight"),
            t(p + ".convs." + std::to_string(i) + ".bias"),
            at::IntArrayRef(s1, 1), at::IntArrayRef(s0, 1),
            at::IntArrayRef(&dil, 1), dim);
        auto y = torch::silu(cv.slice(2, 0, T).transpose(1, 2).contiguous());
        auto gl = t(p + ".gates").select(0, i).reshape({1, 1, dim});
        if (mod.defined()) gl = gl + mod.slice(2, i, i + 1);
        auto term = torch::sigmoid(gl) * y;
        if (first) { acc = term; first = false; } else acc = acc + term;
    }
    if (!windows.empty()) {
        auto xf = xn.to(torch::kFloat32);
        auto cs = xf.cumsum(1);
        auto pos = torch::arange(1, T + 1, xf.options()).reshape({1, T, 1});
        for (int wi = 0; wi < (int)windows.size(); ++wi) {
            int w = windows[wi];
            Tensor avg;
            if (w <= 0 || w > T) {
                avg = cs / pos;
            } else {
                auto shifted = cs.clone();
                shifted.slice(1, 0, w).fill_(0.0f);
                auto prev = cs.slice(1, 0, T - w);
                shifted.slice(1, w, T).copy_(shifted.slice(1, w, T) - prev);
                avg = shifted / pos.clamp_max((float)w);
            }
            auto g = torch::sigmoid(t(p + ".win_gates").select(0, wi).reshape({1, 1, dim}));
            acc = acc + g * avg.to(x.dtype());
        }
    }
    if (mlp_hidden > 0) {
        acc = acc + lin_nb(swiglu(acc, p + ".mlp"), p + ".mlp_out");
    }
    return lin_nb(acc, p + ".out_proj");
}

Tensor V74Model::temporal_block(const Tensor& x, const string& p, int kernel,
                                const vector<int>& dils) const {
    auto y = x + t(p + ".alpha_conv") *
                     dilated_dwconv(ln(x, p + ".norm_conv"), p + ".conv", kernel, dils);
    return y + t(p + ".alpha_mlp") * swiglu(ln(y, p + ".norm_mlp"), p + ".mlp");
}

Tensor V74Model::bit_head(const Tensor& h, const string& p, const Tensor& target_bits,
                          const vector<Tensor>* side, int only_bit) const {
    int B = h.size(0), T = h.size(1);
    auto u = lin(h.to(torch::kFloat32), p + ".h_proj");
    int hid = (int)u.size(2);
    vector<Tensor> logs;
    for (int b = 0; b < 8; ++b) {
        if (only_bit >= 0 && b != only_bit) {
            logs.push_back(torch::zeros({B, T}, u.options()));
            continue;
        }
        auto prefix = torch::zeros_like(target_bits, h.options().dtype(h.dtype()));
        if (b > 0) prefix.slice(2, 0, b).copy_(target_bits.slice(2, 0, b).to(h.dtype()));
        auto z = u + lin_nb(prefix, p + ".prefix_proj") +
                 t(p + ".bit_pos").select(0, b).reshape({1, 1, hid});
        if (side) z = z + side->at(b).to(z.dtype());
        auto feat = torch::gelu(lin(torch::gelu(z), p + ".net.1"));
        auto lb = (feat * t(p + ".out_w").select(0, b).reshape({1, 1, hid}))
                      .sum(-1) + t(p + ".out_b").select(0, b);
        logs.push_back(lb);
    }
    return torch::stack(logs, -1);
}

Tensor V74Model::bit_head_one(const Tensor& h, const string& p,
                              const Tensor& target_bits,
                              const vector<Tensor>* side, int b,
                              const Tensor* u_pre) const {
    auto u = (u_pre && u_pre->defined())
                 ? *u_pre
                 : lin(h.to(torch::kFloat32), p + ".h_proj");
    int hid = (int)u.size(2);
    auto prefix = torch::zeros_like(target_bits, h.options().dtype(h.dtype()));
    if (b > 0) prefix.slice(2, 0, b).copy_(target_bits.slice(2, 0, b).to(h.dtype()));
    auto z = u + lin_nb(prefix, p + ".prefix_proj") +
             t(p + ".bit_pos").select(0, b).reshape({1, 1, hid});
    if (side) z = z + side->at(b).to(z.dtype());
    auto feat = torch::gelu(lin(torch::gelu(z), p + ".net.1"));
    return (feat * t(p + ".out_w").select(0, b).reshape({1, 1, hid}))
               .sum(-1) + t(p + ".out_b").select(0, b);
}

Tensor V74Model::patch_scale_forward(const Tensor& x, const string& p, int P,
                                     int H, int Dh, int chunk) const {
    int B = x.size(0), T = x.size(1), D = x.size(2);
    int M = T / P;
    if (M <= 0) return x;
    auto opts_l = x.options().dtype(torch::kLong);
    auto idx = torch::arange(M, opts_l) * P + (P - 1);
    auto patch_src = x.index_select(1, idx).slice(1, 0, M);
    auto patch_ctx = lin(gla(ln(patch_src, p + ".norm"), p + ".mem", H, Dh, chunk),
                         p + ".out_proj");
    auto completed = torch::floor(
        (torch::arange(T, opts_l) + 1).to(torch::kFloat32) /
        (float)P).to(torch::kLong) - 1;
    auto valid = completed >= 0;
    auto avail = completed.clamp(0, std::max(0, M - 1));
    auto ctx = patch_ctx.index_select(1, avail) *
               valid.to(x.dtype()).reshape({1, T, 1});
    return x + t(p + ".alpha") * ctx;
}

Tensor V74Model::bit_core_encode(const Tensor& input_bits) const {
    auto x0 = bit_encoder(input_bits, "bit_core.bit_encoder");
    auto x = x0;
    int D = cfg.core.d_model, H = cfg.core.n_heads, Dh = cfg.core.head_dim;
    for (int l = 0; l < cfg.core.n_layers; ++l) {
        string p = "bit_core.blocks." + std::to_string(l);
        auto c = dwconv(ln(x, p + ".norm_conv"), p + ".conv", cfg.core.conv_kernel);
        x = x + t(p + ".alpha_conv") * c;
        auto m = gla(ln(x, p + ".norm_mem"), p + ".mem", H, Dh, cfg.core.chunk);
        x = x + t(p + ".alpha_mem") * m;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp") * ml;
    }
    auto h = ln(x + x0, "bit_core.norm_out");
    if (cfg.core.core_dilation_residual) {
        vector<int> dils = {1, 2, 4, 8, 16, 32, 64};
        Tensor cd = multiscale(h, "bit_core.core_dilation", D, dils, {}, 0, 0, Tensor());
        if (cfg.core.core_dilation_mode == "post") h = h + cd;
        else if (cfg.core.core_dilation_mode == "logits_only") {}
        else throw std::runtime_error("v74 core_dilation_mode unsupported: " + cfg.core.core_dilation_mode);
    }
    return h;
}

std::pair<Tensor, Tensor> V74Model::bit_core_forward(const Tensor& input_bits,
                                                     const Tensor& target_bits) const {
    auto h = bit_core_encode(input_bits);
    auto core_logits = bit_head(h, "bit_core.bit_head", target_bits);
    return {h, core_logits};
}

Tensor V74Model::nt_forward(const Tensor& input_bits) const {
    auto x0 = bit_encoder(input_bits, "notokenlm.bit_encoder");
    auto x = x0;
    for (int l = 0; l < cfg.nt.n_layers; ++l) {
        string p = "notokenlm.local_blocks." + std::to_string(l);
        auto c = dwconv(ln(x, p + ".norm_conv"), p + ".conv", cfg.nt.conv_kernel);
        x = x + t(p + ".alpha_conv") * c;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp") * ml;
    }
    for (int i = 0; i < (int)cfg.nt.patch_sizes.size(); ++i) {
        string p = "notokenlm.patch_scales." + std::to_string(i);
        x = patch_scale_forward(x, p, cfg.nt.patch_sizes[i], cfg.nt.n_heads,
                                cfg.nt.head_dim, cfg.nt.chunk);
    }
    return ln(x + x0, "notokenlm.norm_out");
}

Tensor V74Model::bt_forward(const Tensor& input_bits) const {
    auto x0 = bit_encoder(input_bits, "bytelm.bit_encoder");
    auto x = x0;
    for (int l = 0; l < cfg.bt.n_layers; ++l) {
        string p = "bytelm.local_blocks." + std::to_string(l);
        auto c = dilated_dwconv(ln(x, p + ".norm_conv"), p + ".conv",
                                cfg.bt.conv_kernel, cfg.bt.dilations);
        x = x + t(p + ".alpha_conv") * c;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp") * ml;
    }
    x = patch_scale_forward(x, "bytelm.patch_scale", cfg.bt.patch_size,
                            cfg.bt.n_heads, cfg.bt.head_dim, cfg.bt.chunk);
    return ln(x + x0, "bytelm.norm_out");
}

Tensor V74Model::causal_conv_step(const Tensor& x, const string& weight_p,
                                  int kernel, int dilation, const string& key,
                                  V74IncrementalCache& ic) const {
    int B = (int)x.size(0), D = (int)x.size(2);
    auto xf = x.to(torch::kFloat32);
    int R = (kernel - 1) * dilation + 1;
    auto& st = ic.convs[key];
    if (!st.hist.defined()) {
        st.hist = torch::zeros({B, D, R}, xf.options());
        vector<int64_t> idxv((size_t)kernel);
        for (int j = 0; j < kernel; ++j)
            idxv[(size_t)j] = (int64_t)j * dilation;
        st.idx = torch::from_blob(
                     idxv.data(), {kernel},
                     torch::TensorOptions().dtype(torch::kLong))
                     .clone().to(dev);
        st.R = R;
    }
    if (st.hist.size(0) != B || st.hist.size(1) != D ||
        st.hist.size(2) != R)
        throw std::runtime_error("incremental conv cache shape mismatch: " + key);
    if (R > 1)
        st.hist = torch::cat(
            {st.hist.slice(2, 1, R), xf.reshape({B, D, 1})}, 2);
    else
        st.hist = xf.reshape({B, D, 1});
    auto toks = st.hist.index_select(2, st.idx);  // [B,D,k]
    auto w = t(weight_p + ".weight").to(torch::kFloat32).reshape({D, kernel});
    auto y = (toks * w.reshape({1, D, kernel})).sum(-1);  // [B,D]
    if (has(weight_p + ".bias"))
        y = y + t(weight_p + ".bias").to(torch::kFloat32);
    return y.reshape({B, 1, D});
}

Tensor V74Model::dwconv_step(const Tensor& x, const string& p, int kernel,
                             const string& key, V74IncrementalCache& ic) const {
    auto xf = x.to(torch::kFloat32);
    auto cv = causal_conv_step(xf, p + ".conv", kernel, 1, key, ic);
    auto y = torch::silu(cv);
    auto vg = lin_nb(xf, p + ".proj");
    auto parts = vg.chunk(2, -1);
    return (parts[0] + y) * torch::sigmoid(parts[1]);
}

Tensor V74Model::dilated_dwconv_step(const Tensor& x, const string& p,
                                     int kernel, const vector<int>& dils,
                                     const string& key,
                                     V74IncrementalCache& ic) const {
    auto xf = x.to(torch::kFloat32);
    vector<Tensor> outs;
    outs.reserve(dils.size());
    for (int i = 0; i < (int)dils.size(); ++i) {
        auto cv = causal_conv_step(
            xf, p + ".convs." + std::to_string(i), kernel, dils[(size_t)i],
            key + ".c" + std::to_string(i), ic);
        outs.push_back(torch::silu(cv));
    }
    auto y = torch::cat(outs, -1);
    auto vg = lin_nb(y, p + ".mix");
    auto parts = vg.chunk(2, -1);
    return parts[0] * torch::sigmoid(parts[1]);
}

Tensor V74Model::gla_step(const Tensor& x, const string& p, int H, int Dh,
                          const string& key, V74IncrementalCache& ic) const {
    int B = (int)x.size(0);
    int inner = H * Dh;
    auto xf = x.to(torch::kFloat32);
    auto qkv = lin_nb(xf, p + ".qkv").reshape({B, 1, 3, H, Dh});
    auto q = qkv.select(2, 0).transpose(1, 2) *
             (1.0f / std::sqrt((float)Dh));
    auto k = qkv.select(2, 1).transpose(1, 2);
    auto v = qkv.select(2, 2).transpose(1, 2);
    auto raw = lin(xf, p + ".decay_proj").transpose(1, 2);
    auto log_decay =
        -torch::softplus(raw).clamp_min(5e-5f).clamp_max(8.0f);
    auto qf = q.to(torch::kFloat32);
    auto kf = k.to(torch::kFloat32);
    auto vf = v.to(torch::kFloat32);
    auto gf = log_decay.to(torch::kFloat32);
    auto& st = ic.glas[key];
    if (!st.S.defined())
        st.S = torch::zeros({B, H, Dh, Dh}, qf.options());
    auto decay = torch::exp(gf);  // [B,H,1]
    auto kv = kf.transpose(-1, -2).matmul(vf);  // [B,H,Dh,Dh]
    st.S = st.S * decay.unsqueeze(-1) + kv;
    auto y = qf.matmul(st.S);  // [B,H,1,Dh]
    y = y.transpose(1, 2).contiguous().reshape({B, 1, inner});
    y = y * torch::sigmoid(lin_nb(xf, p + ".out_gate"));
    return lin_nb(y, p + ".out_proj");
}

Tensor V74Model::multiscale_step(const Tensor& x, const string& p, int dim,
                                 const vector<int>& dils, int mlp_hidden,
                                 const string& key,
                                 V74IncrementalCache& ic) const {
    auto xf = x.to(torch::kFloat32);
    auto xn = ln(xf, p + ".norm");
    Tensor acc;
    bool first = true;
    for (int i = 0; i < (int)dils.size(); ++i) {
        int d = dils[(size_t)i];
        auto cv = causal_conv_step(
            xn, p + ".convs." + std::to_string(i), 3, d,
            key + ".c" + std::to_string(i), ic);
        auto y = torch::silu(cv);
        auto gl = t(p + ".gates").select(0, i).reshape({1, 1, dim})
                      .to(y.dtype());
        auto term = torch::sigmoid(gl) * y;
        if (first) {
            acc = term;
            first = false;
        } else {
            acc = acc + term;
        }
    }
    if (mlp_hidden > 0)
        acc = acc + lin_nb(swiglu(acc, p + ".mlp"), p + ".mlp_out");
    return lin_nb(acc, p + ".out_proj");
}

Tensor V74Model::patch_scale_step(const Tensor& x, const string& p, int P,
                                  int H, int Dh, const string& key,
                                  V74IncrementalCache& ic) const {
    auto xf = x.to(torch::kFloat32);
    auto& st = ic.patches[key];
    int64_t idx_t = st.tokens;
    st.tokens += 1;
    if (P > 0 && (idx_t + 1) % P == 0) {
        auto pin = ln(xf, p + ".norm");
        auto g = gla_step(pin, p + ".mem", H, Dh, key + ".gla", ic);
        auto pctx = lin(g, p + ".out_proj");
        st.last_ctx = pctx;
        st.has_ctx = true;
    }
    if (!st.has_ctx) return xf;
    return xf + t(p + ".alpha").to(xf.dtype()) * st.last_ctx;
}

Tensor V74Model::bit_core_step(const Tensor& input_bits,
                               V74IncrementalCache& ic) const {
    auto xf = input_bits.to(torch::kFloat32);
    auto x0 = bit_encoder(xf, "bit_core.bit_encoder");
    auto x = x0;
    int D = cfg.core.d_model, H = cfg.core.n_heads, Dh = cfg.core.head_dim;
    for (int l = 0; l < cfg.core.n_layers; ++l) {
        string p = "bit_core.blocks." + std::to_string(l);
        auto c = dwconv_step(ln(x, p + ".norm_conv"), p + ".conv",
                             cfg.core.conv_kernel,
                             "core.conv." + std::to_string(l), ic);
        x = x + t(p + ".alpha_conv").to(x.dtype()) * c;
        auto m = gla_step(ln(x, p + ".norm_mem"), p + ".mem", H, Dh,
                          "core.gla." + std::to_string(l), ic);
        x = x + t(p + ".alpha_mem").to(x.dtype()) * m;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp").to(x.dtype()) * ml;
    }
    auto h = ln(x + x0, "bit_core.norm_out");
    if (cfg.core.core_dilation_residual) {
        vector<int> dils = {1, 2, 4, 8, 16, 32, 64};
        if (cfg.core.core_dilation_mode == "post") {
            auto cd = multiscale_step(h, "bit_core.core_dilation", D, dils,
                                      0, "core.dil", ic);
            h = h + cd;
        } else if (cfg.core.core_dilation_mode != "logits_only") {
            throw std::runtime_error(
                "v74 core_dilation_mode unsupported: " +
                cfg.core.core_dilation_mode);
        }
    }
    return h;
}

Tensor V74Model::nt_step(const Tensor& input_bits,
                         V74IncrementalCache& ic) const {
    auto xf = input_bits.to(torch::kFloat32);
    auto x0 = bit_encoder(xf, "notokenlm.bit_encoder");
    auto x = x0;
    for (int l = 0; l < cfg.nt.n_layers; ++l) {
        string p = "notokenlm.local_blocks." + std::to_string(l);
        auto c = dwconv_step(ln(x, p + ".norm_conv"), p + ".conv",
                             cfg.nt.conv_kernel,
                             "nt.conv." + std::to_string(l), ic);
        x = x + t(p + ".alpha_conv").to(x.dtype()) * c;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp").to(x.dtype()) * ml;
    }
    for (int i = 0; i < (int)cfg.nt.patch_sizes.size(); ++i) {
        string p = "notokenlm.patch_scales." + std::to_string(i);
        x = patch_scale_step(x, p, cfg.nt.patch_sizes[(size_t)i],
                             cfg.nt.n_heads, cfg.nt.head_dim,
                             "nt.patch." + std::to_string(i), ic);
    }
    return ln(x + x0, "notokenlm.norm_out");
}

Tensor V74Model::bt_step(const Tensor& input_bits,
                         V74IncrementalCache& ic) const {
    auto xf = input_bits.to(torch::kFloat32);
    auto x0 = bit_encoder(xf, "bytelm.bit_encoder");
    auto x = x0;
    for (int l = 0; l < cfg.bt.n_layers; ++l) {
        string p = "bytelm.local_blocks." + std::to_string(l);
        auto c = dilated_dwconv_step(
            ln(x, p + ".norm_conv"), p + ".conv", cfg.bt.conv_kernel,
            cfg.bt.dilations, "bt.conv." + std::to_string(l), ic);
        x = x + t(p + ".alpha_conv").to(x.dtype()) * c;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp").to(x.dtype()) * ml;
    }
    x = patch_scale_step(x, "bytelm.patch_scale", cfg.bt.patch_size,
                         cfg.bt.n_heads, cfg.bt.head_dim, "bt.patch", ic);
    return ln(x + x0, "bytelm.norm_out");
}

Tensor V74Model::long_branch_step(const Tensor& input_bits,
                                  V74IncrementalCache& ic) const {
    auto xf = input_bits.to(torch::kFloat32);
    auto x = bit_encoder(xf, "long_branch.bit_encoder");
    int dim = cfg.lb.dim, H = cfg.lb.n_heads, Dh = cfg.lb.head_dim;
    for (int i = 0; i < cfg.lb.n_layers; ++i) {
        string p = "long_branch.blocks." + std::to_string(i);
        auto c = dwconv_step(ln(x, p + ".norm_conv"), p + ".conv",
                             cfg.lb.conv_kernel,
                             "lb.conv." + std::to_string(i), ic);
        x = x + t(p + ".alpha_conv").to(x.dtype()) * c;
        auto m = gla_step(ln(x, p + ".norm_mem"), p + ".mem", H, Dh,
                          "lb.gla." + std::to_string(i), ic);
        x = x + t(p + ".alpha_mem").to(x.dtype()) * m;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp").to(x.dtype()) * ml;
    }
    for (int j = 0; j < (skip_long_ctx ? 0 : cfg.lb.long_ctx_layers); ++j) {
        string p = "long_branch.long_blocks." + std::to_string(j);
        auto m = gla_step(ln(x, p + ".norm_mem"), p + ".mem", H, Dh,
                          "lb.long.gla." + std::to_string(j), ic);
        x = x + t(p + ".alpha_mem").to(x.dtype()) * m;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp").to(x.dtype()) * ml;
    }
    if (!skip_long_dilation && cfg.lb.dilation_residual_layers > 0) {
        vector<int> dils = {1, 2, 4, 8, 16, 32, 64};
        auto dres = multiscale_step(x, "long_branch.dilation_residual",
                                    dim, dils, 0, "lb.dil", ic);
        x = x + dres;
    }
    return ln(x, "long_branch.norm_out");
}

static int64_t v74_parse_tail_offset(const Config& c);

Tensor V74Model::parse_step(const Tensor& input_bits,
                            V74IncrementalCache& ic) const {
    if (cfg.fusion.deep_expand_multilevel_parse == 0 ||
        !has("definition_lexicon.member_keys"))
        return Tensor();
    int B = (int)input_bits.size(0);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto ibf = input_bits.to(torch::kFloat32);
    auto& wt = cached_tensor("bits_pow2_f32", [&]() {
        return torch::tensor({128.0f, 64.0f, 32.0f, 16.0f, 8.0f,
                              4.0f, 2.0f, 1.0f}, fopts);
    });
    auto bnow = (ibf * wt.reshape({1, 1, 8})).sum(-1);  // [B,1]
    auto& pc = ic.parse;
    if (!pc.byte_hist.defined())
        pc.byte_hist = torch::zeros({B, 3}, fopts);
    vector<Tensor> sh;
    sh.reserve(4);
    sh.push_back(bnow);
    sh.push_back(pc.byte_hist.slice(1, 0, 1));
    sh.push_back(pc.byte_hist.slice(1, 1, 2));
    sh.push_back(pc.byte_hist.slice(1, 2, 3));
    pc.byte_hist = torch::cat({bnow, pc.byte_hist.slice(1, 0, 2)}, 1);
    const float freq[8] = {0.011f, 0.019f, 0.031f, 0.047f,
                           0.071f, 0.113f, 0.173f, 0.271f};
    vector<Tensor> lev_parts;
    lev_parts.reserve(4);
    for (int ord = 1; ord <= 4; ++ord) {
        auto h = torch::zeros_like(bnow);
        for (int lag = 0; lag < ord; ++lag) {
            float coeff = (float)(lag * 31 + ord * 17 + 1);
            h = h + sh[(size_t)lag] * coeff;
        }
        vector<Tensor> tri;
        tri.reserve(16);
        for (int j = 0; j < 8; ++j) {
            auto z = h * freq[j];
            tri.push_back(torch::sin(z));
            tri.push_back(torch::cos(z));
        }
        lev_parts.push_back(torch::stack(tri, -1));  // [B,1,16]
    }
    auto lex = torch::cat(lev_parts, -1);  // [B,1,64]
    if (!pc.lex_hist.defined()) {
        pc.lex_hist = torch::zeros({B, 64, 64}, fopts);
        pc.sum8 = torch::zeros({B, 1, 64}, fopts);
        pc.sum64 = torch::zeros({B, 1, 64}, fopts);
        pc.ptr = 0;
        pc.count = 0;
    }
    if (pc.count >= 8) {
        int64_t old8 = (pc.ptr - 8 + 64) % 64;
        pc.sum8 = pc.sum8 - pc.lex_hist.slice(1, old8, old8 + 1);
    }
    if (pc.count >= 64) {
        int64_t old64 = pc.ptr;
        pc.sum64 = pc.sum64 - pc.lex_hist.slice(1, old64, old64 + 1);
    }
    pc.lex_hist.slice(1, pc.ptr, pc.ptr + 1).copy_(lex);
    pc.sum8 = pc.sum8 + lex;
    pc.sum64 = pc.sum64 + lex;
    pc.ptr = (pc.ptr + 1) % 64;
    if (pc.count < 64) ++pc.count;
    auto phrase = pc.sum8 / (float)std::min<int64_t>(pc.count, 8);
    auto sent = pc.sum64 / (float)pc.count;
    auto novelty =
        torch::log1p((lex - phrase).pow(2).mean(-1, true) * 10.0f);
    auto feat = torch::cat({lex, phrase, sent, novelty}, -1);
    if (!pc.loaded) {
        int64_t off = v74_parse_tail_offset(cfg);
        auto take = [&](vector<int64_t> sz, int64_t n) {
            auto v = member_tail_view(off, n, sz);
            off += n;
            return v.to(torch::kFloat32);
        };
        int64_t h = (int64_t)cfg.fusion.hid;
        pc.W_parse = take({32, 193}, 32 * 193);
        pc.b_parse = take({32}, 32);
        pc.W_parse_u = take({h, 32}, h * 32);
        pc.gate_raw = take({1}, 1);
        pc.loaded = true;
    }
    auto state = torch::tanh(feat.matmul(pc.W_parse.t()) +
                             pc.b_parse.reshape({1, 1, 32}));
    auto gate = torch::sigmoid(pc.gate_raw.reshape({1, 1, 1}));
    return state.matmul(pc.W_parse_u.t()) * gate;
}

Tensor V74Model::temporal_features(const Tensor& retr, const Tensor& core_logits,
                                   const Tensor& target_prefix, const Tensor& mask,
                                   const Tensor& input_bits, const Tensor& u_hidden,
                                   const string& attr, int dim, int layers,
                                   const vector<int>& dils, int long_layers,
                                   const vector<int>& long_dils, int kernel,
                                   const vector<int>& windows, bool wide_feat,
                                   int only_bit, bool no_retr) const {
    int B = retr.size(0), T = retr.size(1), R = retr.size(2);
    auto dtype = retr.dtype();
    auto mask_f = mask.to(dtype);
    bool trunc = (only_bit >= 0 && T == 1);
    int nb = trunc ? std::min(8, only_bit + 1) : 8;
    string base = "fusion." + attr;
    Tensor x;
    if (no_retr) {
        // Retrieval/mask features are exactly zero: only cb and p columns of
        // in_proj are active, so project 9 active columns instead of F.
        auto cb_all = core_logits.slice(2, 0, nb).unsqueeze(-1).to(dtype);
        auto& mask_t = prefix_mask_cache[nb];
        if (!mask_t.defined()) {
            auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
            auto col = torch::arange(8, opts).reshape({1, 8});
            auto row = torch::arange(nb, opts).reshape({nb, 1});
            mask_t = (col < row).to(torch::kFloat32);
        }
        auto p_all = target_prefix.to(dtype).unsqueeze(2) *
                     mask_t.to(dtype).reshape({1, 1, nb, 8});
        auto f_act = torch::cat({cb_all, p_all}, -1)
                         .reshape({B, T * nb, 9});
        string key = "tinproj|" + base + "|" + (wide_feat ? "w" : "n") +
                     "|" + std::to_string(R);
        auto it = conv_pack_cache.find(key);
        if (it == conv_pack_cache.end()) {
            auto Wt = t(base + "_in_proj.weight")
                          .to(torch::kCPU, torch::kFloat32).contiguous();
            int64_t Fw = Wt.size(1);
            int64_t dimw = Wt.size(0);
            int cidx = wide_feat ? 2 * R : R;
            int pstart = cidx + 2;
            if (pstart + 8 > Fw)
                throw std::runtime_error("temporal in_proj feature width mismatch");
            const float* wp0 = Wt.data_ptr<float>();
            vector<float> wv((size_t)dimw * 9);
            for (int64_t r = 0; r < dimw; ++r) {
                wv[(size_t)r * 9] = wp0[(size_t)r * Fw + cidx];
                for (int j = 0; j < 8; ++j)
                    wv[(size_t)r * 9 + 1 + j] =
                        wp0[(size_t)r * Fw + pstart + j];
            }
            auto opts_cpu = torch::TensorOptions().dtype(torch::kFloat32);
            auto wpt = torch::from_blob(wv.data(), {dimw, 9}, opts_cpu)
                           .clone().to(dev);
            Tensor bpt;
            if (has(base + "_in_proj.bias"))
                bpt = t(base + "_in_proj.bias").to(torch::kFloat32)
                          .to(dev).contiguous();
            else
                bpt = torch::zeros({dimw}, opts_cpu).to(dev);
            it = conv_pack_cache.emplace(key, std::make_pair(wpt, bpt)).first;
        }
        x = at::linear(f_act.to(it->second.first.dtype()),
                       it->second.first, it->second.second);
    } else {
        vector<Tensor> feats;
        for (int b = 0; b < nb; ++b) {
            auto rb = retr.select(3, b) * mask_f.unsqueeze(-1);
            auto cb = core_logits.select(2, b).unsqueeze(-1).to(dtype);
            auto p = torch::zeros_like(target_prefix, retr.options().dtype(dtype));
            if (b > 0) p.slice(2, 0, b).copy_(target_prefix.slice(2, 0, b).to(dtype));
            auto mean = rb.mean(-1, true);
            auto var = (rb * rb).mean(-1, true) - mean * mean;
            auto stdv = var.clamp_min(0.0f).sqrt();
            auto mx = std::get<0>(rb.max(-1, true));
            auto mn = std::get<0>(rb.min(-1, true));
            auto stats = torch::cat({mean, stdv, mx, mn}, -1);
            vector<Tensor> parts;
            parts.push_back(rb);
            if (wide_feat) parts.push_back(torch::sigmoid(rb) * mask_f.unsqueeze(-1));
            parts.push_back(cb);
            parts.push_back(mask_f.unsqueeze(-1));
            parts.push_back(p);
            parts.push_back(stats);
            feats.push_back(torch::cat(parts, -1));
        }
        auto f = torch::stack(feats, 2).reshape({B, T * nb, -1});
        x = lin(f, base + "_in_proj");
    }
    auto bit_emb_all = t(base + "_bit_emb").reshape({1, 8, dim});
    Tensor bit_emb;
    if (trunc)
        bit_emb = bit_emb_all.slice(1, 0, nb).expand({B, nb, dim});
    else
        bit_emb = bit_emb_all.expand({B, T, 8, dim}).reshape({B, T * 8, dim});
    x = ln(x + bit_emb, base + "_in_norm");
    auto ip = lin_nb(input_bits.to(x.dtype()), base + "_input_proj");
    if (trunc)
        x = x + ip.expand({B, nb, dim});
    else
        x = x + ip.unsqueeze(2).expand({B, T, 8, dim}).reshape({B, T * 8, dim});
    if (u_hidden.defined()) {
        auto up = lin_nb(u_hidden.to(x.dtype()), base + "_u_proj");
        if (trunc)
            x = x + up.expand({B, nb, dim});
        else
            x = x + up.unsqueeze(2).expand({B, T, 8, dim}).reshape({B, T * 8, dim});
    }
    for (int i = 0; i < layers; ++i) {
        string p = base + "_blocks." + std::to_string(i);
        x = temporal_block(x, p, kernel, dils);
    }
    if (long_layers > 0 && !long_dils.empty()) {
        for (int i = 0; i < long_layers; ++i) {
            string p = base + "_long_blocks." + std::to_string(i);
            x = temporal_block(x, p, kernel, long_dils);
        }
    }
    if (attr == "temp_ultra" && !windows.empty()) {
        auto xf = x.to(torch::kFloat32);
        int64_t L = xf.size(1);
        auto cs = xf.cumsum(1);
        auto pos = torch::arange(1, L + 1, xf.options()).reshape({1, L, 1});
        for (int wi = 0; wi < (int)windows.size(); ++wi) {
            int w = windows[wi];
            Tensor avg;
            if (w <= 0 || w > L) {
                avg = cs / pos;
            } else {
                auto shifted = cs.clone();
                shifted.slice(1, 0, w).fill_(0.0f);
                auto prev = cs.slice(1, 0, L - w);
                shifted.slice(1, w, L).copy_(shifted.slice(1, w, L) - prev);
                avg = shifted / pos.clamp_max((float)w);
            }
            x = x + lin_nb(avg.to(x.dtype()), base + "_win_proj." + std::to_string(wi));
        }
    }
    x = ln(x, base + "_out_norm");
    if (trunc) {
        auto out = torch::zeros({B, 1, 8, dim}, x.options());
        out.slice(2, only_bit, only_bit + 1)
            .copy_(x.slice(1, only_bit, only_bit + 1).unsqueeze(2));
        return out;
    }
    return x.reshape({B, T, 8, dim});
}

static Tensor parallel_affine_scan(Tensor a, Tensor b,
                                   const Tensor& init = Tensor()) {
    int64_t T = a.size(1);
    if (T <= 0) return b;
    if (init.defined()) {
        auto a0 = a.slice(1, 0, 1);
        auto b0 = b.slice(1, 0, 1);
        auto bn0 = b0 + a0 * init.unsqueeze(1).to(b.dtype());
        if (T > 1) b = torch::cat({bn0, b.slice(1, 1, T)}, 1);
        else b = bn0;
    }
    for (int64_t off = 1; off < T; off <<= 1) {
        auto Aleft = a.slice(1, 0, T - off);
        auto Bleft = b.slice(1, 0, T - off);
        auto Acur = a.slice(1, off, T);
        auto Bcur = b.slice(1, off, T);
        auto newA = Acur * Aleft;
        auto newB = Bcur + Acur * Bleft;
        if (off > 0) {
            a = torch::cat({a.slice(1, 0, off), newA}, 1);
            b = torch::cat({b.slice(1, 0, off), newB}, 1);
        }
    }
    return b;
}

Tensor V74Model::thought_step(const Tensor& u, const Tensor& state) const {
    const string p = "fusion.deep_expand_thought";
    auto u2 = u.dim() == 3 ? u.squeeze(1) : u;
    auto x = torch::tanh(lin(u2.to(torch::kFloat32), p + ".in_proj"));
    auto s0 = state.to(x.dtype());
    auto wh = torch::cat({t(p + ".gate_h.weight"), t(p + ".rec_h.weight")}, 0).t()
                  .contiguous();
    auto gcx = torch::cat({lin(x, p + ".gate_x"), lin(x, p + ".rec_x")}, -1);
    auto parts = (s0.matmul(wh) + gcx).chunk(2, -1);
    auto gate = torch::sigmoid(parts[0]);
    auto cand = torch::tanh(parts[1]);
    return torch::lerp(s0, cand, gate);
}

Tensor V74Model::thought_forward_seq(const Tensor& u) const {
    const string p = "fusion.deep_expand_thought";
    int B = u.size(0), T = u.size(1);
    int D = cfg.fusion.deep_expand_thought_dim;
    if (D <= 0 || !has(p + ".in_proj.weight"))
        return torch::zeros({B, T, 1}, u.options());
    auto x = torch::tanh(lin(u.to(torch::kFloat32), p + ".in_proj"));
    auto gx = lin(x, p + ".gate_x");
    auto cx = lin(x, p + ".rec_x");
    // One recurrent matmul per byte (concat gate/rec weights), leaky lerp update.
    auto wh = torch::cat({t(p + ".gate_h.weight"), t(p + ".rec_h.weight")}, 0).t()
                  .contiguous();
    auto gcx = torch::cat({gx, cx}, -1);
    if (fast_parallel_scan && T >= 32) {
        Tensor S = torch::zeros({B, T, D}, x.options());
        int iters = std::max(1, fast_scan_iters);
        for (int it = 0; it < iters; ++it) {
            Tensor prev = S;
            if (T > 1) {
                prev = torch::cat({torch::zeros({B, 1, D}, x.options()),
                                   S.slice(1, 0, T - 1)}, 1);
            }
            auto z = prev.matmul(wh) + gcx;
            auto parts = z.chunk(2, -1);
            auto gate = torch::sigmoid(parts[0]);
            auto cand = torch::tanh(parts[1]);
            S = parallel_affine_scan(1.0f - gate, gate * cand);
        }
        return S;
    }
    auto state = torch::zeros({B, D}, x.options());
    vector<Tensor> outs;
    outs.reserve((size_t)T);
    for (int t = 0; t < T; ++t) {
        auto z = state.matmul(wh) + gcx.select(1, t);
        auto parts = z.chunk(2, -1);
        auto gate = torch::sigmoid(parts[0]);
        auto cand = torch::tanh(parts[1]);
        state = torch::lerp(state, cand, gate);
        outs.push_back(state.unsqueeze(1));
    }
    if (outs.empty()) return torch::zeros({B, 0, D}, x.options());
    return torch::cat(outs, 1);
}

static int64_t v74_icl_bridge_offset(const Config& c);
static int64_t v74_icl_adapter_size(const Config& c);
static int64_t v74_icl_extra_template_offset(const Config& c);
static int64_t v74_parse_tail_offset(const Config& c);

Tensor V74Model::parse_forward(const Tensor& input_bits) const {
    if (cfg.fusion.deep_expand_multilevel_parse == 0 ||
        !has("definition_lexicon.member_keys"))
        return Tensor();
    int B = (int)input_bits.size(0), T = (int)input_bits.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto ibf = input_bits.to(torch::kFloat32);
    auto& wt = cached_tensor("bits_pow2_f32", [&]() {
        return torch::tensor({128.0f, 64.0f, 32.0f, 16.0f, 8.0f,
                              4.0f, 2.0f, 1.0f}, fopts);
    });
    auto byte = (ibf * wt.reshape({1, 1, 8})).sum(-1);  // [B,T]
    vector<Tensor> sh;
    sh.push_back(byte);
    for (int lag = 1; lag < 4; ++lag) {
        if (lag >= T) {
            sh.push_back(torch::zeros_like(byte));
        } else {
            sh.push_back(torch::cat(
                {torch::zeros({B, lag}, byte.options()),
                 byte.slice(1, 0, T - lag)}, 1));
        }
    }
    const float freq[8] = {0.011f, 0.019f, 0.031f, 0.047f,
                           0.071f, 0.113f, 0.173f, 0.271f};
    vector<Tensor> lev_parts;
    lev_parts.reserve(4);
    for (int ord = 1; ord <= 4; ++ord) {
        auto h = torch::zeros_like(byte);
        for (int lag = 0; lag < ord; ++lag) {
            float coeff = (float)(lag * 31 + ord * 17 + 1);
            h = h + sh[(size_t)lag] * coeff;
        }
        vector<Tensor> tri;
        tri.reserve(16);
        for (int j = 0; j < 8; ++j) {
            auto z = h * freq[j];
            tri.push_back(torch::sin(z));
            tri.push_back(torch::cos(z));
        }
        lev_parts.push_back(torch::stack(tri, -1));  // [B,T,16]
    }
    auto lex = torch::cat(lev_parts, -1);  // [B,T,64]
    auto smooth = [&](const Tensor& x, int w) {
        auto cs = x.cumsum(1);
        if (T <= w) {
            auto pos = torch::arange(1, T + 1, fopts).reshape({1, T, 1});
            return cs / pos;
        }
        auto shifted = torch::cat(
            {torch::zeros({B, w, x.size(2)}, x.options()),
             cs.slice(1, 0, T - w)}, 1);
        auto pos = torch::arange(1, T + 1, fopts).reshape({1, T, 1});
        return (cs - shifted) / pos.clamp_max((float)w);
    };
    auto phrase = smooth(lex, 8);
    auto sent = smooth(lex, 64);
    auto novelty = torch::log1p((lex - phrase).pow(2).mean(-1, true) * 10.0f);
    auto feat = torch::cat({lex, phrase, sent, novelty}, -1);  // [B,T,193]
    int64_t off = v74_parse_tail_offset(cfg);
    auto take = [&](vector<int64_t> sz, int64_t n) {
        auto v = member_tail_view(off, n, sz);
        off += n;
        return v.to(torch::kFloat32);
    };
    int64_t h = (int64_t)cfg.fusion.hid;
    auto W_parse = take({32, 193}, 32 * 193);
    auto b_parse = take({32}, 32);
    auto W_parse_u = take({h, 32}, h * 32);
    auto gate_raw = take({1}, 1);
    auto state = torch::tanh(feat.matmul(W_parse.t()) +
                             b_parse.reshape({1, 1, 32}));
    auto gate = torch::sigmoid(gate_raw.reshape({1, 1, 1}));
    return state.matmul(W_parse_u.t()) * gate;
}

Tensor V74Model::icl_forward(const Tensor& u, const Tensor& input_bits) const {
    if (cfg.fusion.deep_expand_icl_bridge == 0 ||
        !has("definition_lexicon.member_keys"))
        return torch::zeros_like(u);
    int B = (int)u.size(0), T = (int)u.size(1), H = (int)u.size(2);
    if (T <= 1) return torch::zeros_like(u);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    int64_t h = (int64_t)cfg.fusion.hid;
    if ((int64_t)u.size(2) != h)
        throw std::runtime_error("icl_forward hidden width mismatch");
    int64_t off = v74_icl_bridge_offset(cfg);
    auto take = [&](vector<int64_t> sh, int64_t n) {
        auto v = member_tail_view(off, n, sh);
        off += n;
        return v;
    };
    auto Wq = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wk = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wv = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wo = take({h, 32}, h * 32).to(torch::kFloat32);
    auto gate_raw = take({1}, 1).to(torch::kFloat32);
    auto pair_raw = take({1}, 1).to(torch::kFloat32);
    auto uf = u.to(torch::kFloat32);
    auto q = torch::tanh(uf.matmul(Wq.t()));
    auto k = torch::tanh(uf.matmul(Wk.t()));
    auto v = torch::tanh(uf.matmul(Wv.t()));
    auto scores = q.matmul(k.transpose(-1, -2)) /
                  std::sqrt(32.0f);
    auto idx = torch::arange(T, fopts.dtype(torch::kLong));
    auto tix = idx.unsqueeze(1);
    auto jix = idx.unsqueeze(0);
    auto causal = (jix <= tix).reshape({1, T, T}).to(torch::kFloat32);
    scores = scores + (1.0f - causal) * (-1e4f);
    auto aw = torch::softmax(scores, -1);
    auto ctx = aw.matmul(v);
    // Explicit induction/copy retrieval: match current and previous byte with
    // earlier context pair positions j <= t-2 and retrieve their v states.
    auto ibf = input_bits.to(torch::kFloat32);
    if (ibf.size(0) == 1 && B > 1)
        ibf = ibf.expand({B, ibf.size(1), ibf.size(2)}).contiguous();
    if (ibf.size(1) != T)
        return (ctx.matmul(Wo.t()) * torch::sigmoid(gate_raw.reshape({1, 1, 1})))
            .to(u.dtype());
    auto& wt = cached_tensor("bits_pow2_f32", [&]() {
        return torch::tensor({128.0f, 64.0f, 32.0f, 16.0f, 8.0f,
                              4.0f, 2.0f, 1.0f}, fopts);
    });
    auto byte = (ibf * wt.reshape({1, 1, 8})).sum(-1);
    auto prev = torch::cat({torch::zeros({B, 1}, byte.options()),
                            byte.slice(1, 0, T - 1)}, 1);
    auto mc = (byte.unsqueeze(2) == byte.unsqueeze(1));
    auto mp = (prev.unsqueeze(2) == prev.unsqueeze(1));
    auto causal2 = ((jix + 1) < tix).reshape({1, T, T});
    auto match = (mc & mp & causal2).to(torch::kFloat32);
    auto denom = match.sum(-1, true);
    auto pair_ctx = match.matmul(v) / denom.clamp_min(1.0f);
    auto pair_alpha = torch::sigmoid(pair_raw.reshape({1, 1, 1}));
    auto feat = ctx + pair_alpha * pair_ctx;
    auto gate = torch::sigmoid(gate_raw.reshape({1, 1, 1}));
    return (feat.matmul(Wo.t()) * gate).to(u.dtype());
}

void V74Model::icl_prepare_kv(const Tensor& u, Tensor& k_cache,
                              Tensor& v_cache) const {
    if (cfg.fusion.deep_expand_icl_bridge == 0 ||
        !has("definition_lexicon.member_keys")) {
        k_cache = Tensor();
        v_cache = Tensor();
        return;
    }
    int64_t h = (int64_t)cfg.fusion.hid;
    if ((int64_t)u.size(2) != h)
        throw std::runtime_error("icl_prepare_kv hidden width mismatch");
    int64_t off = v74_icl_bridge_offset(cfg);
    auto take = [&](vector<int64_t> sh, int64_t n) {
        auto v = member_tail_view(off, n, sh);
        off += n;
        return v;
    };
    take({32, h}, 32 * h);  // Wq
    auto Wk = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wv = take({32, h}, 32 * h).to(torch::kFloat32);
    auto uf = u.to(torch::kFloat32);
    k_cache = torch::tanh(uf.matmul(Wk.t()));
    v_cache = torch::tanh(uf.matmul(Wv.t()));
}

Tensor V74Model::icl_cached_last(const Tensor& u_last, const Tensor& bits_full,
                                 Tensor& k_cache, Tensor& v_cache,
                                 bool append_last) const {
    if (cfg.fusion.deep_expand_icl_bridge == 0 ||
        !has("definition_lexicon.member_keys") || !k_cache.defined())
        return torch::zeros_like(u_last);
    int B = (int)u_last.size(0);
    int Tc = (int)k_cache.size(1);
    int T = (int)bits_full.size(1);
    if (B != 1)
        throw std::runtime_error("icl_cached_last expects batch=1");
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    int64_t h = (int64_t)cfg.fusion.hid;
    int64_t off = v74_icl_bridge_offset(cfg);
    auto take = [&](vector<int64_t> sh, int64_t n) {
        auto v = member_tail_view(off, n, sh);
        off += n;
        return v;
    };
    auto Wq = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wk = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wv = take({32, h}, 32 * h).to(torch::kFloat32);
    auto Wo = take({h, 32}, h * 32).to(torch::kFloat32);
    auto gate_raw = take({1}, 1).to(torch::kFloat32);
    auto pair_raw = take({1}, 1).to(torch::kFloat32);
    auto uf = u_last.to(torch::kFloat32).reshape({1, h});
    auto k_new = torch::tanh(uf.matmul(Wk.t())).reshape({1, 1, 32});
    auto v_new = torch::tanh(uf.matmul(Wv.t())).reshape({1, 1, 32});
    if (append_last) {
        k_cache = torch::cat({k_cache, k_new}, 1);
        v_cache = torch::cat({v_cache, v_new}, 1);
        Tc += 1;
    }
    if (Tc != T)
        throw std::runtime_error("icl_cached_last cache/sequence length mismatch");
    auto q_last = torch::tanh(uf.matmul(Wq.t())).reshape({1, 1, 32});
    auto scores = q_last.matmul(k_cache.transpose(-1, -2)) /
                  std::sqrt(32.0f);
    auto aw = torch::softmax(scores, -1);
    auto ctx = aw.matmul(v_cache);  // [1,1,32]
    auto ibf = bits_full.to(torch::kFloat32);
    if (ibf.size(0) != 1 || T < 3) {
        auto gate = torch::sigmoid(gate_raw.reshape({1, 1, 1}));
        return (ctx.matmul(Wo.t()) * gate).to(u_last.dtype());
    }
    auto& wt = cached_tensor("bits_pow2_f32", [&]() {
        return torch::tensor({128.0f, 64.0f, 32.0f, 16.0f, 8.0f,
                              4.0f, 2.0f, 1.0f}, fopts);
    });
    auto byte = (ibf * wt.reshape({1, 1, 8})).sum(-1);  // [1,T]
    auto prev = torch::cat({torch::zeros({1, 1}, byte.options()),
                            byte.slice(1, 0, T - 1)}, 1);
    auto last_b = byte.slice(1, T - 1, T);
    auto last_p = prev.slice(1, T - 1, T);
    auto eq_c = (byte == last_b);       // [1,T]
    auto eq_p = (prev == last_p);       // [1,T]
    auto idx = torch::arange(T, fopts.dtype(torch::kLong));
    auto mask = (idx < (T - 2)).reshape({1, T});
    auto match = (eq_c & eq_p & mask).to(torch::kFloat32);
    auto denom = match.sum(-1, true).clamp_min(1.0f);
    auto pair_ctx = match.unsqueeze(-1).mul(v_cache).sum(1, true) / denom.unsqueeze(-1);
    auto pair_alpha = torch::sigmoid(pair_raw.reshape({1, 1, 1}));
    auto feat = ctx + pair_alpha * pair_ctx;
    auto gate = torch::sigmoid(gate_raw.reshape({1, 1, 1}));
    return (feat.matmul(Wo.t()) * gate).to(u_last.dtype());
}

SuperposOut V74Model::superpos_forward(const Tensor& u, const Tensor& thought_seq,
                                          const Tensor& thought_aux,
                                          const Tensor& input_bits,
                                          const Tensor* concept_intake,
                                          const Tensor* monitor_state_in,
                                          Tensor* monitor_state_out,
                                          bool update_monitor,
                                          const Tensor* meta_state_in,
                                          Tensor* meta_state_out) const {
    SuperposOut out;
    int Ds = cfg.fusion.deep_expand_superpos_dim;
    if (Ds <= 0 || !has("fusion.superpos.word_chain_table") ||
        !has("fusion.superpos.slot_u.weight"))
        return out;
    if (Ds != 64)
        throw std::runtime_error("superpos_forward expects superpos_dim=64");
    int B = (int)u.size(0), T = (int)u.size(1);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto uf = u.to(torch::kFloat32);
    Tensor ts = thought_seq.defined() ? thought_seq.to(torch::kFloat32)
                                      : torch::zeros({B, T, 64}, fopts);
    if (ts.size(0) == 1 && B > 1)
        ts = ts.expand({B, ts.size(1), ts.size(2)}).contiguous();
    if (ts.size(1) == 1 && T > 1)
        ts = ts.expand({B, T, ts.size(2)}).contiguous();
    Tensor ta = thought_aux.defined() ? thought_aux.to(torch::kFloat32)
                                      : torch::zeros({B, T, V74_THOUGHT_AUX_DIM}, fopts);
    if (ta.dim() == 4) ta = ta.reshape({B, T, V74_THOUGHT_AUX_DIM});
    if (ta.size(0) == 1 && B > 1)
        ta = ta.expand({B, ta.size(1), ta.size(2)}).contiguous();
    if (ta.size(1) == 1 && T > 1)
        ta = ta.expand({B, T, ta.size(2)}).contiguous();
    Tensor ib = input_bits.to(torch::kFloat32);
    if (ib.size(0) == 1 && B > 1)
        ib = ib.expand({B, ib.size(1), ib.size(2)}).contiguous();
    if (ib.size(1) == 1 && T > 1)
        ib = ib.expand({B, T, ib.size(2)}).contiguous();
    // Bit/hex/byte intake features for the current byte chain position.
    auto bhfeat = byte_hex_features(ib, ib, 0);
    auto bit_in = bhfeat[0];   // [B,T,29]
    auto hex_in = bhfeat[1];   // [B,T,64]
    auto byte_in = bhfeat[2];  // [B,T,33]
    auto aux4 = ta.reshape({B, T, V74_THOUGHT_HORIZONS, 8});
    if (concept_intake && concept_intake->defined()) {
        Tensor ci = concept_intake->to(torch::kFloat32);
        if (ci.dim() == 3) ci = ci.reshape({B, T, 8});
        else ci = ci.reshape({ci.size(0) * ci.size(1), 8}).reshape({B, T, 8});
        auto z3 = torch::zeros({B, T, V74_THOUGHT_HORIZONS - 1, 8}, fopts);
        auto ci4 = torch::cat({ci.unsqueeze(2), z3}, 2);
        aux4 = aux4 + ci4;
    }
    auto pbits = torch::sigmoid(aux4);
    // Deterministic word-chain hash address into the superposition table.
    auto& tab = t("fusion.superpos.word_chain_table");
    int64_t rows = tab.size(0);
    int64_t rowdim = tab.size(1);
    if (rowdim % 4 != 0)
        throw std::runtime_error("superpos word_chain_table row width must be divisible by 4");
    int64_t Dtab = rowdim / 4;
    auto ib_bin = (ib > 0.5f).to(torch::kLong).reshape({B, T, 8});
    auto pb_bin = (pbits > 0.5f).to(torch::kLong).reshape({B, T, 32});
    auto ts_bin = (ts > 0.0f).to(torch::kLong);
    auto bits_flat = torch::cat({ib_bin, pb_bin, ts_bin}, -1);
    int64_t F = bits_flat.size(-1);
    auto fv = torch::arange(F, fopts.dtype(torch::kLong));
    auto mult = torch::remainder(
        (fv.to(torch::kFloat64) * 2654435761.0 + 12345.0).to(torch::kLong), rows);
    auto hash = torch::remainder(
        (bits_flat * mult.reshape({1, 1, F})).sum(-1), rows);
    auto trows = tab.index_select(0, hash.reshape({-1}))
                    .reshape({B, T, V74_THOUGHT_HORIZONS, Dtab})
                    .to(torch::kFloat32);
    auto mm = [&](const Tensor& x, const string& name) {
        return x.matmul(t("fusion.superpos." + name + ".weight").t());
    };
    auto xbase = mm(uf, "slot_u") + mm(bit_in, "slot_bit") +
                 mm(hex_in, "slot_hex") + mm(byte_in, "slot_byte");
    auto x_h = xbase.unsqueeze(2) +
               pbits.matmul(t("fusion.superpos.slot_bits.weight").t()) +
               trows.matmul(t("fusion.superpos.slot_table.weight").t()) +
               t("fusion.superpos.slot_horizon").reshape({1, 1, V74_THOUGHT_HORIZONS, Ds}) +
               t("fusion.superpos.slot_bias").reshape({1, 1, V74_THOUGHT_HORIZONS, Ds});
    auto prev0 = mm(ts, "slot_thought");
    auto prev = prev0.unsqueeze(2).expand_as(x_h);
    auto gate = torch::sigmoid(
        x_h.matmul(t("fusion.superpos.gate_x.weight").t()) +
        prev.matmul(t("fusion.superpos.gate_h.weight").t()) +
        t("fusion.superpos.gate_bias").reshape({1, 1, V74_THOUGHT_HORIZONS, Ds}));
    auto cand = torch::tanh(
        x_h.matmul(t("fusion.superpos.rec_x.weight").t()) +
        prev.matmul(t("fusion.superpos.rec_h.weight").t()) +
        t("fusion.superpos.rec_bias").reshape({1, 1, V74_THOUGHT_HORIZONS, Ds}));
    auto S = prev + gate * (cand - prev);
    auto S_tok = S + pbits.matmul(t("fusion.superpos.str_bits.weight").t());
    // Meta-reason over the 4 horizon slots as a string of 4 tokens.
    auto Q = S_tok.matmul(t("fusion.superpos.attn_q.weight").t());
    auto K = S_tok.matmul(t("fusion.superpos.attn_k.weight").t());
    auto V = S_tok.matmul(t("fusion.superpos.attn_v.weight").t());
    auto sc = Q.matmul(K.transpose(-1, -2)) / std::sqrt((double)Ds);
    sc = sc + t("fusion.superpos.attn_pos").reshape({1, 1, V74_THOUGHT_HORIZONS, V74_THOUGHT_HORIZONS});
    auto aw = torch::softmax(sc, -1);
    auto A = aw.matmul(V).matmul(t("fusion.superpos.attn_o.weight").t()) +
             t("fusion.superpos.attn_o.bias").reshape({1, 1, 1, Ds});
    A = S_tok + A;
    auto Amean = A.mean(2);
    auto meta_in = torch::cat({Amean, pbits.reshape({B, T, 32})}, -1);
    auto meta = torch::tanh(meta_in.matmul(t("fusion.superpos.meta.weight").t()) +
                            t("fusion.superpos.meta.bias"));
    // Next word-chain analysis from meta + fused hidden.
    auto chain_in = torch::cat({meta, uf}, -1);
    auto chain_hidden = torch::tanh(
        chain_in.matmul(t("fusion.superpos.chain.weight").t()) +
        t("fusion.superpos.chain.bias"));
    // Bit-first reasoning: bit intake + chain analysis, mixed with parallel hex/byte paths.
    auto bf_in = torch::cat({bit_in, chain_hidden}, -1);
    auto bit_first = torch::tanh(bf_in.matmul(t("fusion.superpos.bit_first.weight").t()) +
                                 t("fusion.superpos.bit_first.bias"));
    auto hex_ctx = torch::tanh(hex_in.matmul(t("fusion.superpos.hex_ctx.weight").t()) +
                               t("fusion.superpos.hex_ctx.bias"));
    auto byte_ctx = torch::tanh(byte_in.matmul(t("fusion.superpos.byte_ctx.weight").t()) +
                                t("fusion.superpos.byte_ctx.bias"));
    auto bf_mix_in = torch::cat({bit_first, hex_ctx, byte_ctx}, -1);
    auto bf_state = torch::tanh(bf_mix_in.matmul(t("fusion.superpos.bf_mix.weight").t()) +
                          t("fusion.superpos.bf_mix.bias"));
    auto meta_gate = torch::sigmoid(meta.matmul(t("fusion.superpos.bf_gate.weight").t()) +
                                    t("fusion.superpos.bf_gate.bias"));
    bf_state = bf_state * meta_gate;
    Tensor mon_bit, mon_conf, mon_lane_aux, mon_meta_aux, mon_free_aux, mon_self_bit, mon_self_conf, mon_state_final;
    bool monitor_on = update_monitor && has("fusion.superpos.read_conf.weight") &&
                      has("fusion.monitor.in.weight");
    if (monitor_on) {
        int Dm = (int)t("fusion.monitor.in.weight").size(0);
        bool meta_on = cfg.fusion.deep_expand_meta_monitor != 0;
        auto lane_bf = bf_state.unsqueeze(2).expand({B, T, V74_THOUGHT_HORIZONS, bf_state.size(-1)});
        auto lane_feat = torch::cat({lane_bf, pbits}, -1);  // [B,T,4,32+8]
        auto Win = t("fusion.monitor.in.weight");
        auto bin = t("fusion.monitor.in.bias");
        auto Wgx = t("fusion.monitor.gate_x.weight");
        auto Wgh = t("fusion.monitor.gate_h.weight");
        auto bgx = t("fusion.monitor.gate_x.bias");
        auto Wrx = t("fusion.monitor.rec_x.weight");
        auto Wrh = t("fusion.monitor.rec_h.weight");
        auto brx = t("fusion.monitor.rec_x.bias");
        auto lane = t("fusion.monitor.lane");
        auto lgb = t("fusion.monitor.lane_gate_bias").reshape({1, V74_THOUGHT_HORIZONS, 1});
        int64_t off_lane = 32 * 96 + 32 +
                           (int64_t)cfg.fusion.deep_hid * 32 +
                           (int64_t)cfg.fusion.hid * 32 + 8 * 32;
        auto Wlane = member_tail_view(off_lane, 8 * Dm, {8, Dm});
        auto blane = member_tail_view(off_lane + 8 * Dm, 8, {8});
        int64_t mo = off_lane + 8 * Dm + 8;
        auto take = [&](vector<int64_t> sh, int64_t n) {
            auto v = member_tail_view(mo, n, sh);
            mo += n;
            return v;
        };
        Tensor Wmi, bmi, Wmgx, Wmgh, bmg, Wmrx, Wmrh, bmr, Wm2l;
        Tensor Wmo, bmo, Wmc, bmc, Wmr_g, Wmaux, bmaux;
        if (meta_on) {
            Wmi = take({32, Dm + bf_state.size(-1)}, 32 * (Dm + bf_state.size(-1)));
            bmi = take({32}, 32);
            Wmgx = take({32, 32}, 1024);
            Wmgh = take({32, 32}, 1024);
            bmg = take({32}, 32);
            Wmrx = take({32, 32}, 1024);
            Wmrh = take({32, 32}, 1024);
            bmr = take({32}, 32);
            Wm2l = take({Dm, 32}, Dm * 32);
            Wmo = take({8, 32}, 256);
            bmo = take({8}, 8);
            Wmc = take({1, 32}, 32);
            bmc = take({1}, 1);
            Wmr_g = take({32, 32}, 1024);
            Wmaux = take({32, 32}, 1024);
            bmaux = take({32}, 32);
        }
        Tensor M;
        if (monitor_state_in && monitor_state_in->defined()) {
            M = monitor_state_in->to(torch::kFloat32);
            if (M.dim() == 2) M = M.unsqueeze(0);
            if (M.size(0) == 1 && B > 1)
                M = M.expand({B, V74_THOUGHT_HORIZONS, Dm}).contiguous();
        } else {
            M = torch::zeros({B, V74_THOUGHT_HORIZONS, Dm}, fopts);
        }
        Tensor G;
        if (meta_on) {
            if (meta_state_in && meta_state_in->defined()) {
                G = meta_state_in->to(torch::kFloat32);
                if (G.dim() == 3) G = G.reshape({G.size(0), 32});
                if (G.size(0) == 1 && B > 1) G = G.expand({B, 32}).contiguous();
            } else {
                G = torch::zeros({B, 32}, fopts);
            }
        }
        Tensor mon_flat, mon_lanes, meta_flat;
        if (fast_parallel_scan && T >= 32) {
            Tensor M_init = M;
            Tensor G_init = meta_on ? G : Tensor();
            Tensor lane_feat_f = lane_feat.to(fopts);
            Tensor base_x = lane_feat_f.matmul(Win.t()) +
                            bin.reshape({1, 1, 1, Dm}) +
                            lane.reshape({1, 1, V74_THOUGHT_HORIZONS, Dm});
            Tensor Mtraj = torch::zeros({B, T, V74_THOUGHT_HORIZONS, Dm}, fopts);
            Tensor Gtraj;
            if (meta_on) Gtraj = torch::zeros({B, T, 32}, fopts);
            auto shift_init = [&](const Tensor& S, const Tensor& init) {
                if (T > 1)
                    return torch::cat({init.unsqueeze(1), S.slice(1, 0, T - 1)}, 1);
                return init.unsqueeze(1).expand({B, 1, S.size(2), S.size(3)});
            };
            int iters = std::max(1, fast_scan_iters);
            for (int it = 0; it < iters; ++it) {
                auto prevM = shift_init(Mtraj, M_init);
                auto xin = base_x;
                if (meta_on) {
                    auto prevG = torch::cat(
                        {G_init.unsqueeze(1), Gtraj.slice(1, 0, T - 1)}, 1);
                    xin = xin + prevG.matmul(Wm2l.t()).unsqueeze(2);
                }
                auto x4 = torch::tanh(xin);
                auto gate = torch::sigmoid(
                    x4.matmul(Wgx.t()) + prevM.matmul(Wgh.t()) +
                    bgx.reshape({1, 1, 1, Dm}) +
                    lgb.reshape({1, 1, V74_THOUGHT_HORIZONS, 1}));
                auto cand = torch::tanh(
                    x4.matmul(Wrx.t()) + prevM.matmul(Wrh.t()) +
                    brx.reshape({1, 1, 1, Dm}));
                Mtraj = parallel_affine_scan(1.0f - gate, gate * cand, M_init);
                if (meta_on) {
                    auto mean_lanes = Mtraj.mean(2);
                    auto feat_m = torch::cat({mean_lanes, bf_state}, -1);
                    auto xm = torch::tanh(feat_m.matmul(Wmi.t()) +
                                          bmi.reshape({1, 1, 32}));
                    auto prevG = torch::cat(
                        {G_init.unsqueeze(1), Gtraj.slice(1, 0, T - 1)}, 1);
                    auto gm = torch::sigmoid(
                        xm.matmul(Wmgx.t()) + prevG.matmul(Wmgh.t()) +
                        bmg.reshape({1, 1, 32}));
                    auto cm = torch::tanh(
                        xm.matmul(Wmrx.t()) + prevG.matmul(Wmrh.t()) +
                        bmr.reshape({1, 1, 32}));
                    Gtraj = parallel_affine_scan(1.0f - gm, gm * cm, G_init);
                }
            }
            mon_lanes = Mtraj;
            mon_flat = Mtraj.reshape({B, T, V74_THOUGHT_HORIZONS * Dm});
            M = Mtraj.select(1, T - 1);
            if (meta_on) {
                meta_flat = Gtraj;
                G = Gtraj.select(1, T - 1);
            }
        } else {
            vector<Tensor> mtokens, mlane, mgtok;
            mtokens.reserve((size_t)T);
            mlane.reserve((size_t)T);
            if (meta_on) mgtok.reserve((size_t)T);
            for (int tt = 0; tt < T; ++tt) {
                auto ft = lane_feat.select(1, tt);  // [B,4,40]
                auto xin = ft.matmul(Win.t()) + bin.reshape({1, 1, Dm}) +
                           lane.reshape({1, V74_THOUGHT_HORIZONS, Dm});
                if (meta_on) xin = xin + G.matmul(Wm2l.t()).unsqueeze(1);
                auto x = torch::tanh(xin);
                auto prev = M;
                auto gate = torch::sigmoid(x.matmul(Wgx.t()) + prev.matmul(Wgh.t()) +
                                           bgx.reshape({1, 1, Dm}) + lgb);
                auto cand = torch::tanh(x.matmul(Wrx.t()) + prev.matmul(Wrh.t()) +
                                        brx.reshape({1, 1, Dm}));
                M = prev + gate * (cand - prev);
                if (meta_on) {
                    auto mean_lanes = M.mean(1);
                    auto feat_m = torch::cat({mean_lanes, bf_state.select(1, tt)}, -1);
                    auto xm = torch::tanh(feat_m.matmul(Wmi.t()) + bmi.reshape({1, 32}));
                    auto prevG = G;
                    auto gm = torch::sigmoid(xm.matmul(Wmgx.t()) + prevG.matmul(Wmgh.t()) +
                                             bmg.reshape({1, 32}));
                    auto cm = torch::tanh(xm.matmul(Wmrx.t()) + prevG.matmul(Wmrh.t()) +
                                          bmr.reshape({1, 32}));
                    G = prevG + gm * (cm - prevG);
                    mgtok.push_back(G);
                }
                mtokens.push_back(M.reshape({B, V74_THOUGHT_HORIZONS * Dm}));
                mlane.push_back(M);
            }
            mon_flat = torch::stack(mtokens, 1);  // [B,T,4*Dm]
            mon_lanes = torch::stack(mlane, 1);   // [B,T,4,Dm]
            if (meta_on) meta_flat = torch::stack(mgtok, 1);
        }
        out.monitor_lanes = mon_lanes.reshape({B, T, V74_THOUGHT_HORIZONS * Dm});
        mon_bit = mon_flat.matmul(t("fusion.monitor.out.weight").t()) +
                  t("fusion.monitor.out.bias");
        mon_conf = torch::sigmoid(mon_flat.matmul(t("fusion.monitor.conf.weight").t()) +
                                  t("fusion.monitor.conf.bias"));
        mon_state_final = M;
        if (monitor_state_out) *monitor_state_out = M;
        auto Wr = member_tail_view(0, 32 * V74_THOUGHT_HORIZONS * Dm,
                                   {32, (int64_t)V74_THOUGHT_HORIZONS * Dm});
        auto br = member_tail_view(32 * V74_THOUGHT_HORIZONS * Dm, 32, {32});
        auto reason_pre = mon_flat.matmul(Wr.t()) + br.reshape({1, 1, 32});
        if (meta_on) {
            out.meta_g = meta_flat;
            auto meta_bit = meta_flat.matmul(Wmo.t()) + bmo.reshape({1, 1, 8});
            auto meta_conf = torch::sigmoid(meta_flat.matmul(Wmc.t()) +
                                            bmc.reshape({1, 1, 1}));
            mon_bit = mon_bit + meta_bit * meta_conf;
            mon_conf = 0.5f * (mon_conf + meta_conf);
            reason_pre = reason_pre + meta_flat.matmul(Wmr_g.t());
            mon_meta_aux = (meta_flat.matmul(Wmaux.t()) +
                            bmaux.reshape({1, 1, 32}));
            if (meta_state_out) *meta_state_out = G;
        }
        if (cfg.fusion.deep_expand_freeform_self != 0) {
            int64_t fo = 32 * 96 + 32 + (int64_t)cfg.fusion.deep_hid * 32 +
                         (int64_t)cfg.fusion.hid * 32 + 8 * 32 +
                         8 * Dm + 8 + 9129 + 3;
            auto ftake = [&](vector<int64_t> sh, int64_t n) {
                auto v = member_tail_view(fo, n, sh);
                fo += n;
                return v;
            };
            auto Wp = ftake({Dm, 8}, Dm * 8);
            auto Wr0 = ftake({Dm, 32}, Dm * 32);
            auto br0 = ftake({Dm}, Dm);
            auto Wq = ftake({Dm, Dm}, Dm * Dm);
            auto Wk = ftake({Dm, Dm}, Dm * Dm);
            auto Wv = ftake({Dm, Dm}, Dm * Dm);
            auto Wrr = ftake({Dm, Dm}, Dm * Dm);
            auto Wru = ftake({Dm, Dm}, Dm * Dm);
            auto Wur = ftake({Dm, Dm}, Dm * Dm);
            auto Wfaux = ftake({8, Dm}, 8 * Dm);
            auto bfaux = ftake({8}, 8);
            auto Wfbit = ftake({8, Dm}, 8 * Dm);
            auto bfbit = ftake({8}, 8);
            auto Wfconf = ftake({1, Dm}, Dm);
            auto bfconf = ftake({1}, 1);
            auto Wfr = ftake({32, Dm}, 32 * Dm);
            auto U = mon_lanes + pbits.matmul(Wp.t());
            auto R = torch::tanh(reason_pre.matmul(Wr0.t()) +
                                 br0.reshape({1, 1, Dm}));
            float invd = 1.0f / std::sqrt((float)Dm);
            bool logic_tpl = cfg.fusion.deep_expand_logic_templates != 0;
            bool tpl7 = logic_tpl && cfg.fusion.deep_expand_icl_bridge != 0;
            Tensor Wctrl, Wcu, bctrl, Wpi;
            if (logic_tpl) {
                int64_t toff = 32 * 96 + 32 + (int64_t)cfg.fusion.deep_hid * 32 +
                               (int64_t)cfg.fusion.hid * 32 + 8 * 32 +
                               8 * Dm + 8 + 9129 + 3 + 5633;
                auto ttake = [&](vector<int64_t> sh, int64_t n) {
                    auto v = member_tail_view(toff, n, sh);
                    toff += n;
                    return v;
                };
                Wctrl = ttake({5, Dm}, 5 * Dm);
                Wcu = ttake({5, Dm}, 5 * Dm);
                bctrl = ttake({5}, 5);
                Wpi = ttake({32, 5}, 160);
                if (tpl7) {
                    int64_t xoff = v74_icl_extra_template_offset(cfg);
                    auto xtake = [&](vector<int64_t> sh, int64_t n) {
                        auto v = member_tail_view(xoff, n, sh);
                        xoff += n;
                        return v;
                    };
                    auto Wctrl2 = xtake({2, Dm}, 2 * Dm);
                    auto Wcu2 = xtake({2, Dm}, 2 * Dm);
                    auto bctrl2 = xtake({2}, 2);
                    auto Wpi2 = xtake({32, 2}, 64);
                    Wctrl = torch::cat({Wctrl.to(torch::kFloat32),
                                        Wctrl2.to(torch::kFloat32)}, 0);
                    Wcu = torch::cat({Wcu.to(torch::kFloat32),
                                      Wcu2.to(torch::kFloat32)}, 0);
                    bctrl = torch::cat({bctrl.to(torch::kFloat32),
                                        bctrl2.to(torch::kFloat32)}, 0);
                    Wpi = torch::cat({Wpi.to(torch::kFloat32),
                                      Wpi2.to(torch::kFloat32)}, 1);
                }
            }
            Tensor pi_final;
            for (int it = 0; it < 2; ++it) {
                auto Qv = R.matmul(Wq.t());
                auto meanU = U.mean(2);
                Tensor Rn;
                Tensor pi_last;
                if (logic_tpl) {
                    Tensor masks = cached_tensor("superpos_tpl_masks5", [&]() {
                        return torch::tensor(
                            {{1.0f,0.0f,0.0f,0.0f},{0.0f,1.0f,0.0f,0.0f},{0.0f,0.0f,1.0f,0.0f},{0.0f,0.0f,0.0f,1.0f},
                             {0.5f,0.5f,0.0f,0.0f},{0.33f,0.34f,0.33f,0.0f},{0.0f,0.33f,0.34f,0.33f},{0.0f,0.0f,0.5f,0.5f},
                             {0.25f,0.25f,0.25f,0.25f},{0.0f,0.33f,0.33f,0.34f},{0.0f,0.0f,0.5f,0.5f},{0.0f,0.0f,0.0f,1.0f},
                             {1.0f,0.0f,0.0f,0.0f},{0.5f,0.5f,0.0f,0.0f},{0.33f,0.33f,0.34f,0.0f},{0.25f,0.25f,0.25f,0.25f},
                             {1.0f,0.5f,0.5f,0.5f},{0.5f,1.0f,0.5f,0.5f},{0.5f,0.5f,1.0f,0.5f},{0.5f,0.5f,0.5f,1.0f}},
                            fopts).reshape({5, 4, 4});
                    });
                    int n_tpl = 5;
                    if (tpl7) {
                        auto& extra = cached_tensor("superpos_tpl_masks2", [&]() {
                            return torch::tensor(
                                {{1.0f,0.0f,0.0f,0.0f,
                                  0.5f,0.5f,0.0f,0.0f,
                                  0.0f,0.5f,0.5f,0.0f,
                                  0.0f,0.0f,0.5f,0.5f,
                                  0.25f,0.25f,0.25f,0.25f,
                                  0.5f,0.5f,0.0f,0.0f,
                                  1.0f,0.0f,0.0f,0.0f,
                                  0.0f,1.0f,0.0f,0.0f}},
                                fopts).reshape({2, 4, 4});
                        });
                        masks = torch::cat({masks, extra}, 0);
                        n_tpl = 7;
                    }
                    // Normalize each template mask row to sum 1.
                    masks = masks / masks.sum(-1, true).clamp_min(1e-6f);
                    auto plog = R.matmul(Wctrl.t()) + meanU.matmul(Wcu.t()) +
                                bctrl.reshape({1, 1, n_tpl});
                    auto pi = torch::softmax(plog, -1);  // [B,T,n_tpl]
                    pi_last = pi;
                    auto Rk_store = vector<Tensor>();
                    Rk_store.reserve((size_t)n_tpl);
                    for (int k = 0; k < n_tpl; ++k) {
                        auto mk = masks.select(0, k);
                        auto Uk = torch::matmul(mk.reshape({1, 4, 4}),
                                                U.reshape({(int64_t)B * T, 4, Dm}))
                                      .reshape({B, T, 4, Dm});
                        auto Kk = Uk.matmul(Wk.t());
                        auto Vk = Uk.matmul(Wv.t());
                        auto sc = (Kk * Qv.unsqueeze(2)).sum(-1) * invd;
                        auto aw = torch::softmax(sc, -1);
                        auto ctx_u = (Vk * aw.unsqueeze(-1)).sum(2);
                        auto Rk = torch::tanh(R.matmul(Wrr.t()) +
                                              ctx_u.matmul(Wru.t()));
                        Rk_store.push_back(Rk);
                    }
                    auto Rstack = torch::stack(Rk_store, 2); // [B,T,n_tpl,Dm]
                    Rn = (Rstack * pi.unsqueeze(-1)).sum(2);
                } else {
                    auto Kv = U.matmul(Wk.t());
                    auto Vv = U.matmul(Wv.t());
                    auto sc = (Kv * Qv.unsqueeze(2)).sum(-1) * invd;
                    auto aw = torch::softmax(sc, -1);
                    auto ctx_u = (Vv * aw.unsqueeze(-1)).sum(2);
                    Rn = torch::tanh(R.matmul(Wrr.t()) + ctx_u.matmul(Wru.t()));
                }
                auto msg = Rn.matmul(Wur.t());
                auto gate = torch::sigmoid((U * msg.unsqueeze(2)).sum(-1) * invd);
                U = U + 0.5f * (msg.unsqueeze(2) * gate.unsqueeze(-1));
                R = 0.5f * (R + Rn);
                if (logic_tpl && pi_last.defined()) {
                    pi_final = pi_last;
                    reason_pre = reason_pre + pi_last.matmul(Wpi.t());
                }
            }
            if (pi_final.defined()) out.template_pi = pi_final;
            mon_free_aux = ((U + R.unsqueeze(2)).matmul(Wfaux.t()) +
                            bfaux.reshape({1, 1, 1, 8})).reshape({B, T, 32});
            mon_self_bit = R.matmul(Wfbit.t()) + bfbit.reshape({1, 1, 8});
            mon_self_conf = torch::sigmoid(R.matmul(Wfconf.t()) +
                                           bfconf.reshape({1, 1, 1}));
            reason_pre = reason_pre + R.matmul(Wfr.t());
        }
        out.reason = torch::tanh(reason_pre).to(u.dtype());
        mon_lane_aux = (mon_lanes.matmul(Wlane.t()) +
                        blane.reshape({1, 1, 1, 8})).reshape({B, T, 32});
    }
    Tensor bit_logits, aux_logits, context, hier;
    if (has("fusion.superpos.read_conf.weight")) {
        // Refined gated low-rank readout over all superposition/meta/bit-first features.
        auto pflat = pbits.reshape({B, T, 32});
        auto read_in = torch::cat({bf_state, meta, Amean, pflat, chain_hidden}, -1);
        auto conf = torch::sigmoid(
            read_in.matmul(t("fusion.superpos.read_conf.weight").t()) +
            t("fusion.superpos.read_conf.bias")).reshape({B, T, 1});
        bit_logits = (read_in.matmul(t("fusion.superpos.bit_head.weight").t()) +
                      t("fusion.superpos.bit_head.bias")) *
                     torch::tanh(t("fusion.superpos.bit_gate")).reshape({1, 1, 8});
        aux_logits = (read_in.matmul(t("fusion.superpos.aux_head.weight").t()) +
                      t("fusion.superpos.aux_head.bias")) *
                     torch::tanh(t("fusion.superpos.aux_gate")).reshape({1, 1, 32});
        auto c1 = torch::tanh(read_in.matmul(t("fusion.superpos.context1.weight").t()) +
                              t("fusion.superpos.context1.bias"));
        auto c2 = c1.matmul(t("fusion.superpos.context2.weight").t()) +
                  t("fusion.superpos.context2.bias");
        c2 = layer_norm_t(c2, t("fusion.superpos.context_norm.weight"),
                          t("fusion.superpos.context_norm.bias"), 1e-5f);
        context = c2 * torch::tanh(t("fusion.superpos.context_gate")).reshape({1, 1, -1});
        auto h1 = torch::tanh(read_in.matmul(t("fusion.superpos.hier1.weight").t()) +
                              t("fusion.superpos.hier1.bias"));
        auto h2 = h1.matmul(t("fusion.superpos.hier2.weight").t()) +
                  t("fusion.superpos.hier2.bias");
        h2 = layer_norm_t(h2, t("fusion.superpos.hier_norm.weight"),
                          t("fusion.superpos.hier_norm.bias"), 1e-5f);
        hier = h2 * torch::tanh(t("fusion.superpos.hier_gate")).reshape({1, 1, -1});
        if (mon_bit.defined())
            bit_logits = bit_logits + mon_bit * mon_conf;
        if (mon_free_aux.defined()) {
            aux_logits = aux_logits + mon_free_aux;
        } else {
            if (mon_lane_aux.defined())
                aux_logits = aux_logits + mon_lane_aux;
            if (mon_meta_aux.defined())
                aux_logits = aux_logits + mon_meta_aux;
        }
        if (mon_self_bit.defined())
            bit_logits = bit_logits + mon_self_bit * mon_self_conf;
        bit_logits = bit_logits * conf;
        aux_logits = aux_logits * conf;
        context = context * conf;
        hier = hier * conf;
    } else {
        aux_logits = chain_hidden.matmul(t("fusion.superpos.chain_head.weight").t()) +
                     t("fusion.superpos.chain_head.bias");
        bit_logits = bf_state.matmul(t("fusion.superpos.bit_head.weight").t()) +
                     t("fusion.superpos.bit_head.bias");
        auto ctx_in = torch::cat({bf_state, meta}, -1);
        context = ctx_in.matmul(t("fusion.superpos.context.weight").t()) +
                  t("fusion.superpos.context.bias");
        hier = meta.matmul(t("fusion.superpos.hier.weight").t()) +
               t("fusion.superpos.hier.bias");
    }
    out.bit_logits = bit_logits.to(u.dtype());
    out.aux_logits = aux_logits.to(u.dtype());
    out.context = context.to(u.dtype());
    out.hier = hier.to(u.dtype());
    return out;
}

SuperposOut V74Model::superpos_feedback(SuperposOut sp,
                                           const Tensor& reason_prev) const {
    if (!reason_prev.defined() || !has("definition_lexicon.member_keys"))
        return sp;
    if (!has("fusion.superpos.read_conf.weight") || !has("fusion.monitor.in.weight"))
        return sp;
    int64_t Dr = 32;
    int64_t Dctx = (int64_t)cfg.fusion.deep_hid;
    int64_t Dhier = (int64_t)cfg.fusion.hid;
    auto rp = reason_prev.to(torch::kFloat32);
    // Layout in member_keys tail: reason W [32,96], b [32],
    // fb_ctx [dh,32], fb_hier [h,32], fb_bit [8,32].
    int64_t off = Dr * 96 + 32;
    auto Wc = member_tail_view(off, Dctx * Dr, {Dctx, Dr}); off += Dctx * Dr;
    auto Wh = member_tail_view(off, Dhier * Dr, {Dhier, Dr}); off += Dhier * Dr;
    auto Wb = member_tail_view(off, 8 * Dr, {8, Dr});
    Tensor gc, gh, gb;
    if (cfg.fusion.deep_expand_reason_gate != 0) {
        int64_t gate_off = 32 * 96 + 32 + (int64_t)cfg.fusion.deep_hid * 32 +
                           (int64_t)cfg.fusion.hid * 32 + 8 * 32 + 8 * 24 + 8 +
                           9129;
        auto gv = member_tail_view(gate_off, 3, {3});
        auto gt = torch::tanh(gv.to(torch::kFloat32));
        gc = gt.select(0, 0); gh = gt.select(0, 1); gb = gt.select(0, 2);
    }
    if (sp.context.defined()) {
        auto v = rp.matmul(Wc.t());
        if (gc.defined()) v = v * gc;
        sp.context = sp.context + v.to(sp.context.dtype());
    }
    if (sp.hier.defined()) {
        auto v = rp.matmul(Wh.t());
        if (gh.defined()) v = v * gh;
        sp.hier = sp.hier + v.to(sp.hier.dtype());
    }
    if (sp.bit_logits.defined()) {
        auto v = rp.matmul(Wb.t());
        if (gb.defined()) v = v * gb;
        sp.bit_logits = sp.bit_logits + v.to(sp.bit_logits.dtype());
    }
    return sp;
}

Tensor V74Model::fusion_forward_projected(const Tensor& pc, const Tensor& pn,
                                          const Tensor& pb, const Tensor& target_bits,
                                          const Tensor& core_logits,
                                          const Tensor& retr_logits,
                                          const Tensor& retr_mask,
                                          const Tensor& input_bits,
                                          const Tensor& long_hidden,
                                          const Tensor& thought_state_in,
                                          Tensor* thought_state_out,
                                          Tensor* thought_aux_out,
                                          const SuperposOut* superpos_in,
                                          const Tensor* concept_logits_pre,
                                          Tensor* reason_out,
                                          int only_bit,
                                          const Tensor* icl_residual_in,
                                          const Tensor* parse_residual_in,
                                          Tensor* monitor_out,
                                          Tensor* meta_g_out,
                                          Tensor* pi_out) const {
    int B = pc.size(0), T = pc.size(1);
    int R = cfg.fusion.n_retrieval_channels;
    int h = cfg.fusion.hid;
    auto opts = pc.options();
    bool pf_fus = std::getenv("V74_PROFILE_FUSION") != nullptr;
    auto pfclock = []() {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    auto pfsync = [](const Tensor& x) {
        if (x.defined() && x.numel() > 0)
            (void)x.flatten().slice(0, 0, 1).item<float>();
    };
    double pf_start = pf_fus ? pfclock() : 0.0;
    double pf_pre = 0.0, pf_temp = 0.0, pf_deep = 0.0, pf_final = 0.0;
    double pf_concept = 0.0;
    Tensor retr, mask;
    if (!retr_logits.defined()) {
        retr = torch::zeros({B, T, R, 8}, opts);
        mask = torch::zeros({B, T}, opts);
    } else {
        retr = retr_logits.to(pc.dtype());
        if (retr.dim() == 3) retr = retr.unsqueeze(-2).expand({B, T, R, 8});
        mask = retr_mask.defined() ? retr_mask.to(pc.dtype())
                                   : torch::ones({B, T}, opts);
        auto& rmask = retrieval_rmask();
        retr = retr * rmask.reshape({1, 1, R, 1}).to(retr.dtype());
    }
    auto u = pc + pn + pb;
    if (has("fusion.long_proj.weight") && long_hidden.defined())
        u = u + lin_nb(long_hidden.to(u.dtype()), "fusion.long_proj");
    if (cfg.fusion.deep_expand_icl_bridge != 0) {
        if (T > 1) {
            auto icl = icl_forward(u, input_bits);
            if (icl.defined()) u = u + icl.to(u.dtype());
        }
        if (icl_residual_in && icl_residual_in->defined())
            u = u + icl_residual_in->to(u.dtype());
    }
    if (cfg.fusion.deep_expand_multilevel_parse != 0) {
        if (parse_residual_in && parse_residual_in->defined()) {
            u = u + parse_residual_in->to(u.dtype());
        } else {
            auto pres = parse_forward(input_bits);
            if (pres.defined()) u = u + pres.to(u.dtype());
        }
    }
    float xscale = training ? 1.0f : inference_expand_scale;
    Tensor thought_seq, state_h, state_hier, state_head, collapse_logits, thought_aux;
    if (cfg.fusion.deep_expand_thought_dim > 0 &&
        has("fusion.deep_expand_thought.in_proj.weight")) {
        if (thought_state_in.defined()) {
            thought_seq = thought_state_in.to(u.dtype());
            if (thought_seq.dim() == 2) thought_seq = thought_seq.unsqueeze(1);
            if (thought_seq.size(0) == 1 && B > 1)
                thought_seq = thought_seq.expand({B, thought_seq.size(1),
                                                  thought_seq.size(2)}).contiguous();
            if (thought_seq.size(1) == 1 && T > 1)
                thought_seq = thought_seq.expand({B, T, thought_seq.size(2)}).contiguous();
        } else {
            thought_seq = thought_forward_seq(u);
        }
        if (thought_state_out) *thought_state_out = thought_seq;
        thought_aux = lin(thought_seq, "fusion.deep_expand_thought.aux_head");
        state_h = lin(thought_seq, "fusion.deep_expand_thought.out_proj");
        state_hier = lin(thought_seq, "fusion.deep_expand_thought.hier_proj");
        state_head = lin(thought_seq, "fusion.deep_expand_thought.head");
        if (xscale != 1.0f) {
            state_h = state_h * xscale;
            state_hier = state_hier * xscale;
            state_head = state_head * xscale;
        }
    }
    bool have_sp = false;
    SuperposOut sp;
    Tensor concept_logits;
    bool concept_precomputed = false;
    bool concept_ready =
        cfg.fusion.concept_field_units > 0 &&
        (has("fusion.concept_field.word_keys") ||
         (concept_param_backed() && has("fusion.param_field.unit_valid") &&
          has("fusion.param_field.active_rows") &&
          has("definition_lexicon.member_keys"))) &&
        has("fusion.deep_expand_concept.q_proj.weight");
    auto fit_concept = [&](Tensor x) {
        if (!x.defined()) return x;
        if (x.dim() >= 3) {
            if (x.size(0) == 1 && B > 1)
                x = x.expand({B, x.size(1), x.size(2)}).contiguous();
            if (x.size(1) == 1 && T > 1)
                x = x.expand({B, T, x.size(2)}).contiguous();
        }
        return x;
    };
    if (cfg.fusion.deep_expand_superpos_dim > 0 &&
        has("fusion.superpos.word_chain_table")) {
        if (superpos_in) {
            sp = *superpos_in;
            auto fit_sp = [&](Tensor x) {
                if (!x.defined()) return x;
                if (x.dim() >= 3) {
                    if (x.size(0) == 1 && B > 1)
                        x = x.expand({B, x.size(1), x.size(2)}).contiguous();
                    if (x.size(1) == 1 && T > 1)
                        x = x.expand({B, T, x.size(2)}).contiguous();
                }
                return x;
            };
            sp.bit_logits = fit_sp(sp.bit_logits);
            sp.aux_logits = fit_sp(sp.aux_logits);
            sp.context = fit_sp(sp.context);
            sp.hier = fit_sp(sp.hier);
            have_sp = sp.bit_logits.defined();
        } else {
            auto apply_seq_feedback = [&](SuperposOut& s) {
                if (!s.reason.defined() ||
                    !has("fusion.superpos.read_conf.weight") ||
                    !has("fusion.monitor.in.weight"))
                    return;
                auto rr = s.reason.to(torch::kFloat32);
                Tensor rp;
                if (T > 1) {
                    auto z = torch::zeros({rr.size(0), 1, rr.size(2)}, rr.options());
                    rp = torch::cat({z, rr.slice(1, 0, T - 1)}, 1);
                } else {
                    rp = torch::zeros_like(rr);
                }
                s = superpos_feedback(s, rp);
            };
            bool two_pass = cfg.fusion.deep_expand_superpos_loop != 0 && concept_ready;
            sp = superpos_forward(u, thought_seq, thought_aux, input_bits,
                                  nullptr, nullptr, nullptr, !two_pass);
            have_sp = sp.bit_logits.defined();
            if (have_sp && !two_pass) apply_seq_feedback(sp);
            if (have_sp && two_pass) {
                Tensor hier_q1 = u;
                if (state_hier.defined())
                    hier_q1 = hier_q1 + state_hier.to(u.dtype());
                if (sp.hier.defined())
                    hier_q1 = hier_q1 + (sp.hier.to(u.dtype()) * xscale);
                double pf_c_t0 = 0.0;
                if (pf_fus) {
                    pfsync(hier_q1);
                    pf_c_t0 = pfclock();
                }
                Tensor c1 = concept_read(hier_q1);
                if (pf_fus) {
                    if (c1.defined()) pfsync(c1);
                    pf_concept += pfclock() - pf_c_t0;
                }
                if (c1.defined()) {
                    concept_logits = c1;
                    concept_precomputed = true;
                    Tensor ci = (xscale != 1.0f) ? (c1 * xscale) : c1;
                    sp = superpos_forward(u, thought_seq, thought_aux,
                                          input_bits, &ci);
                    have_sp = sp.bit_logits.defined();
                } else {
                    sp = superpos_forward(u, thought_seq, thought_aux,
                                          input_bits);
                    have_sp = sp.bit_logits.defined();
                }
                if (have_sp) apply_seq_feedback(sp);
            }
        }
        if (have_sp) {
            if (sp.aux_logits.defined()) {
                if (!thought_aux.defined()) thought_aux = sp.aux_logits;
                else thought_aux = thought_aux + sp.aux_logits.to(thought_aux.dtype());
            }
            if (state_h.defined() && sp.context.defined()) {
                if (sp.context.size(-1) != state_h.size(-1))
                    throw std::runtime_error("superpos context width mismatch");
                state_h = state_h + sp.context.to(state_h.dtype()) * xscale;
            }
            if (state_hier.defined() && sp.hier.defined()) {
                if (sp.hier.size(-1) != state_hier.size(-1))
                    throw std::runtime_error("superpos hier width mismatch");
                state_hier = state_hier + sp.hier.to(state_hier.dtype()) * xscale;
            }
        }
    }
    if (thought_aux.defined()) {
        if (thought_aux_out) *thought_aux_out = thought_aux;
        if (has("fusion.deep_expand_concept.collapse_gate")) {
            auto aux4 = thought_aux.to(torch::kFloat32)
                            .reshape({B, T, V74_THOUGHT_HORIZONS, 8});
            auto cg = t("fusion.deep_expand_concept.collapse_gate").to(torch::kFloat32);
            auto cl = (aux4 * cg.reshape({1, 1, V74_THOUGHT_HORIZONS, 8})).sum(2);
            if (xscale != 1.0f) cl = cl * xscale;
            collapse_logits = cl;
        }
    }
    Tensor hier_q = u;
    if (state_hier.defined()) hier_q = u + state_hier.to(u.dtype());
    Tensor hier_logits;
    if (cfg.fusion.deep_expand_hier_units > 0 &&
        has("fusion.deep_expand_hier.word_keys") &&
        has("fusion.deep_expand_hier.read_gate"))
        hier_logits = hier_read(hier_q);
    if (hier_logits.defined() && xscale != 1.0f)
        hier_logits = hier_logits * xscale;
    if (!concept_precomputed) {
        if (concept_logits_pre && cfg.fusion.concept_field_units > 0) {
            concept_logits = fit_concept(*concept_logits_pre);
        } else if (concept_ready) {
            concept_logits = concept_read(hier_q);
        }
    }
    if (concept_logits.defined() && xscale != 1.0f)
        concept_logits = concept_logits * xscale;
    if (pf_fus) {
        pfsync(u);
        if (concept_logits.defined()) pfsync(concept_logits);
        pf_pre = pfclock() - pf_start;
    }
    Tensor temp_ctx, temp_wide_ctx, temp_ultra_ctx;
    bool profile_fusion_tmp = std::getenv("V74_PROFILE_TRAIN") != nullptr;
    double pft0 = profile_fusion_tmp ? pfclock() : 0.0;
    if (cfg.fusion.temporal_dim > 0)
        temp_ctx = temporal_features(retr, core_logits, target_bits, mask,
                                     input_bits, u, "temp", cfg.fusion.temporal_dim,
                                     cfg.fusion.temporal_layers,
                                     cfg.fusion.temporal_dilations,
                                     cfg.fusion.temporal_long_layers,
                                     cfg.fusion.temporal_long_dilations,
                                     cfg.fusion.temporal_kernel, {}, false, only_bit,
                                     !retr_logits.defined());
    if (skip_temporal_wide && cfg.fusion.temporal_wide_dim > 0)
        temp_wide_ctx = torch::zeros({B, T, 8, cfg.fusion.temporal_wide_dim},
                                     pc.options());
    else if (cfg.fusion.temporal_wide_dim > 0)
        temp_wide_ctx = temporal_features(retr, core_logits, target_bits, mask,
                                          input_bits, u, "temp_wide",
                                          cfg.fusion.temporal_wide_dim,
                                          cfg.fusion.temporal_wide_layers,
                                          cfg.fusion.temporal_wide_dilations,
                                          cfg.fusion.temporal_wide_long_layers,
                                          cfg.fusion.temporal_wide_long_dilations,
                                          cfg.fusion.temporal_wide_kernel, {}, true, only_bit,
                                          !retr_logits.defined());
    if (skip_temporal_ultra && cfg.fusion.temporal_ultra_dim > 0)
        temp_ultra_ctx = torch::zeros({B, T, 8, cfg.fusion.temporal_ultra_dim},
                                      pc.options());
    else if (cfg.fusion.temporal_ultra_dim > 0)
        temp_ultra_ctx = temporal_features(retr, core_logits, target_bits, mask,
                                           input_bits, u, "temp_ultra",
                                           cfg.fusion.temporal_ultra_dim,
                                           cfg.fusion.temporal_ultra_layers,
                                           cfg.fusion.temporal_ultra_dilations,
                                           0, {}, cfg.fusion.temporal_ultra_kernel,
                                           cfg.fusion.temporal_ultra_windows, true, only_bit,
                                           !retr_logits.defined());
    if (profile_fusion_tmp)
        std::cout << "V74_FUSION_TEMP_MS T=" << T
                  << " us=" << (pfclock() - pft0) * 1e6 << "\n";
    if (pf_fus) {
        if (temp_ultra_ctx.defined()) pfsync(temp_ultra_ctx);
        else if (temp_wide_ctx.defined()) pfsync(temp_wide_ctx);
        else if (temp_ctx.defined()) pfsync(temp_ctx);
        pf_temp = pfclock() - pf_start - pf_pre;
    }
    Tensor deep_long;
    if (cfg.fusion.deep_hid > 0 && has("fusion.deep_long_proj.weight")) {
        if (long_hidden.defined())
            deep_long = lin_nb(long_hidden.to(u.dtype()), "fusion.deep_long_proj");
        else
            deep_long = torch::zeros({B, T, u.size(2)}, u.options());
    }
    vector<Tensor> outs;
    auto uf = u.to(torch::kFloat32);
    auto coref = core_logits.to(torch::kFloat32);
    auto maskf = mask.to(torch::kFloat32);
    auto retrf = retr.to(torch::kFloat32);
    bool vectorize_deep = fast_vector_fusion && only_bit < 0 &&
                          cfg.fusion.deep_hid > 0 &&
                          has("fusion.deep_net.1.weight");
    vector<Tensor> z_bits(8), p_bits(8), ctx_b_bits(8),
                   ctxw_b_bits(8), ctxu_b_bits(8);
    Tensor dd_all, expand_all;
    auto build_bit_z = [&](int b, Tensor& p_out, Tensor& z_out,
                           Tensor& ctx_b, Tensor& ctxw_b, Tensor& ctxu_b) {
        auto p = torch::zeros_like(target_bits, u.options().dtype(u.dtype()));
        if (b > 0) p.slice(2, 0, b).copy_(target_bits.slice(2, 0, b).to(u.dtype()));
        vector<Tensor> scals;
        scals.push_back(core_logits.select(2, b).to(u.dtype()));
        scals.push_back(mask.to(u.dtype()));
        if (R > 0) {
            auto rb = retr.select(3, b);
            for (int r = 0; r < R; ++r)
                scals.push_back(rb.select(2, r).to(u.dtype()) * mask.to(u.dtype()));
        }
        auto sc = torch::stack(scals, -1);
        auto z = u + lin_nb(p, "fusion.prefix_proj") +
                 t("fusion.bit_pos").select(0, b).reshape({1, 1, h}) +
                 lin_nb(sc, "fusion.scalar_proj");
        if (temp_ctx.defined()) {
            ctx_b = temp_ctx.select(2, b);
            z = z + lin_nb(ctx_b.to(z.dtype()), "fusion.temp_h_proj." + std::to_string(b));
        }
        if (temp_wide_ctx.defined()) {
            ctxw_b = temp_wide_ctx.select(2, b);
            z = z + lin_nb(ctxw_b.to(z.dtype()), "fusion.temp_wide_h_proj." + std::to_string(b));
        }
        if (temp_ultra_ctx.defined()) {
            ctxu_b = temp_ultra_ctx.select(2, b);
            z = z + lin_nb(ctxu_b.to(z.dtype()), "fusion.temp_ultra_h_proj." + std::to_string(b));
        }
        p_out = p; z_out = z;
    };
    if (vectorize_deep) {
        for (int b = 0; b < 8; ++b)
            build_bit_z(b, p_bits[b], z_bits[b], ctx_b_bits[b],
                        ctxw_b_bits[b], ctxu_b_bits[b]);
        int dh = cfg.fusion.deep_hid;
        auto z_all = torch::stack(z_bits, 2);  // [B,T,8,h]
        vector<Tensor> retr_bits;
        retr_bits.reserve(8);
        for (int b = 0; b < 8; ++b) retr_bits.push_back(retr.select(3, b));
        auto retr_all = torch::stack(retr_bits, 2);  // [B,T,8,R]
        vector<Tensor> parts;
        parts.push_back(z_all);
        parts.push_back(retr_all.to(z_all.dtype()));
        parts.push_back(core_logits.unsqueeze(-1).to(z_all.dtype()));
        parts.push_back(mask.reshape({B, T, 1, 1}).expand({B, T, 8, 1}).to(z_all.dtype()));
        parts.push_back(torch::stack(p_bits, 2).to(z_all.dtype()));
        if (temp_ctx.defined())
            parts.push_back(torch::stack(ctx_b_bits, 2).to(z_all.dtype()));
        if (temp_wide_ctx.defined())
            parts.push_back(torch::stack(ctxw_b_bits, 2).to(z_all.dtype()));
        if (temp_ultra_ctx.defined())
            parts.push_back(torch::stack(ctxu_b_bits, 2).to(z_all.dtype()));
        if (has("fusion.deep_long_proj.weight") && deep_long.defined())
            parts.push_back(deep_long.to(z_all.dtype()).unsqueeze(2)
                                .expand({B, T, 8, deep_long.size(-1)}));
        auto fd_in = torch::cat(parts, -1);
        auto fd_base = ln(fd_in, "fusion.deep_net.0");
        fd_base = torch::gelu(lin_bf16(fd_base, "fusion.deep_net.1"));
        fd_base = torch::gelu(lin_bf16(fd_base, "fusion.deep_net.3"));
        fd_base = torch::gelu(lin_bf16(fd_base, "fusion.deep_net.5"));
        auto dd = (fd_base * t("fusion.deep_out_w")
                                 .reshape({1, 1, 8, dh}).to(fd_base.dtype())).sum(-1) +
                  t("fusion.deep_out_b").reshape({1, 1, 8}).to(fd_base.dtype());
        dd_all = 4.0f * torch::tanh(dd.to(torch::kFloat32) / 4.0f);
        if (cfg.fusion.deep_expand_blocks > 0 ||
            has("fusion.deep_expand_out.weight")) {
            auto fd_exp = fd_base;
            if (cfg.fusion.deep_expand_hex > 0 &&
                has("fusion.deep_expand_enc_bit.weight")) {
                vector<Tensor> fbits, fhex, fbyte;
                int64_t bdim = t("fusion.deep_expand_enc_byte.weight").size(1);
                for (int b = 0; b < 8; ++b) {
                    auto bf = byte_hex_features(input_bits, p_bits[b], b);
                    fbits.push_back(bf[0]);
                    fhex.push_back(bf[1]);
                    Tensor yf = bf[2];
                    if (yf.size(-1) > bdim) yf = yf.slice(-1, 0, bdim);
                    fbyte.push_back(yf);
                }
                auto eb = lin_bf16(torch::stack(fbits, 2).to(fd_exp.dtype()),
                                   "fusion.deep_expand_enc_bit");
                auto eh = lin_bf16(torch::stack(fhex, 2).to(fd_exp.dtype()),
                                   "fusion.deep_expand_enc_hex");
                auto ey = lin_bf16(torch::stack(fbyte, 2).to(fd_exp.dtype()),
                                   "fusion.deep_expand_enc_byte");
                auto scales = t("fusion.deep_expand_enc_scale");
                auto sb = scales.select(0, 0).reshape({1, 1, 1, dh}).to(fd_exp.dtype());
                auto sh = scales.select(0, 1).reshape({1, 1, 1, dh}).to(fd_exp.dtype());
                auto sy = scales.select(0, 2).reshape({1, 1, 1, dh}).to(fd_exp.dtype());
                fd_exp = fd_exp + (eb * sb + eh * sh + ey * sy).to(fd_exp.dtype());
            }
            if (state_h.defined()) {
                auto shh = state_h.to(fd_exp.dtype());
                if (shh.dim() == 3) shh = shh.unsqueeze(2);
                fd_exp = fd_exp + shh;
            }
            for (int bi = 0; bi < cfg.fusion.deep_expand_blocks; ++bi) {
                string ep = "fusion.deep_expand." + std::to_string(bi);
                if (cfg.fusion.deep_expand_arch == "symbiotic") {
                    auto x = ln(fd_exp, ep + ".norm");
                    auto gate = torch::sigmoid(lin_bf16(x, ep + ".gate"));
                    auto v = lin_bf16_nb(x, ep + ".w13");
                    auto vparts = v.chunk(2, -1);
                    auto hh = lin_bf16_nb(torch::silu(vparts[0]) * vparts[1], ep + ".w2");
                    auto sc = t(ep + ".layer_scale")
                                  .reshape({1, 1, 1, dh}).to(hh.dtype());
                    fd_exp = fd_exp + gate.to(hh.dtype()) * sc * hh;
                } else {
                    auto y = ln(fd_exp, ep + ".norm");
                    y = torch::gelu(lin_bf16(y, ep + ".fc1"));
                    y = lin_bf16(y, ep + ".fc2");
                    fd_exp = fd_exp + y;
                }
            }
            if (has("fusion.deep_expand_out.weight")) {
                auto ew = t("fusion.deep_expand_out.weight")
                              .reshape({1, 1, 8, dh}).to(fd_exp.dtype());
                auto expand = (fd_exp * ew).sum(-1) +
                              t("fusion.deep_expand_out.bias")
                                  .reshape({1, 1, 8}).to(fd_exp.dtype());
                expand_all = expand.to(torch::kFloat32);
            }
        }
    }
    if (pf_fus) {
        if (expand_all.defined()) pfsync(expand_all);
        else if (dd_all.defined()) pfsync(dd_all);
        pf_deep = pfclock() - pf_start - pf_pre - pf_temp;
    }
    for (int b = 0; b < 8; ++b) {
        if (only_bit >= 0 && b != only_bit) {
            outs.push_back(torch::zeros_like(core_logits.select(2, b)));
            continue;
        }
        Tensor p, z, ctx_b, ctxw_b, ctxu_b;
        if (vectorize_deep) {
            p = p_bits[b]; z = z_bits[b];
            ctx_b = ctx_b_bits[b]; ctxw_b = ctxw_b_bits[b];
            ctxu_b = ctxu_b_bits[b];
        } else {
            build_bit_z(b, p, z, ctx_b, ctxw_b, ctxu_b);
        }
        auto feat = torch::gelu(lin(torch::gelu(z), "fusion.net.1"));
        auto delta = (feat * t("fusion.out_w").select(0, b).reshape({1, 1, h}))
                         .sum(-1) + t("fusion.out_b").select(0, b);
        if (ctx_b.defined())
            delta = delta + lin(ctx_b, "fusion.temp_out." + std::to_string(b)).squeeze(-1).to(delta.dtype());
        if (ctxw_b.defined())
            delta = delta + lin(ctxw_b, "fusion.temp_wide_out." + std::to_string(b)).squeeze(-1).to(delta.dtype());
        if (ctxu_b.defined())
            delta = delta + lin(ctxu_b, "fusion.temp_ultra_out." + std::to_string(b)).squeeze(-1).to(delta.dtype());
        delta = 4.0f * torch::tanh(delta / 4.0f);
        if (cfg.fusion.wide_hid > 0) {
            int wh = cfg.fusion.wide_hid;
            auto a = torch::gelu(z);
            auto b1 = torch::gelu(lin(a, "fusion.wide_net.1"));
            auto b2 = torch::gelu(lin(b1, "fusion.wide_net.3"));
            auto wd = (b2 * t("fusion.wide_out_w").select(0, b).reshape({1, 1, wh})).sum(-1);
            wd = 4.0f * torch::tanh(wd / 4.0f);
            delta = delta + t("fusion.wide_alpha").select(0, b).to(delta.dtype()) *
                                wd.to(delta.dtype());
        }
        auto retr_b = retr.select(3, b).to(u.dtype());
        auto retr_lin = (t("fusion.retr_linear").select(0, b).reshape({1, 1, R}) *
                         retr_b * mask.unsqueeze(-1).to(u.dtype())).sum(-1);
        auto base_b = core_logits.select(2, b).to(u.dtype()) *
                          t("fusion.core_scale").select(0, b) +
                      t("fusion.core_bias").select(0, b) + delta + retr_lin;
        auto apply_attn = [&](const Tensor& ctx, const string& attn_p,
                              const string& scale_p) {
            auto scores = lin(ctx, attn_p);
            auto sc_core = scores.slice(2, 0, 1);
            auto sc_retr = scores.slice(2, 1, 1 + R);
            auto cond = (mask.unsqueeze(-1) <= 0.0f).expand_as(sc_retr);
            sc_retr = torch::where(cond, torch::full_like(sc_retr, -1e4f), sc_retr);
            auto scat = torch::cat({sc_core, sc_retr}, -1);
            auto w = torch::softmax(scat.to(torch::kFloat32), -1).to(base_b.dtype());
            auto experts = torch::cat({core_logits.select(2, b).unsqueeze(-1).to(w.dtype()),
                                       retr.select(3, b).to(w.dtype())}, -1);
            auto mix = (w * experts).sum(-1);
            base_b = base_b + t(scale_p).select(0, b).to(base_b.dtype()) *
                                  (mix - core_logits.select(2, b).to(base_b.dtype()));
        };
        if (ctx_b.defined() && R > 0)
            apply_attn(ctx_b, "fusion.temp_attn." + std::to_string(b), "fusion.temp_attn_scale");
        if (ctxw_b.defined() && R > 0)
            apply_attn(ctxw_b, "fusion.temp_wide_attn." + std::to_string(b), "fusion.temp_wide_attn_scale");
        if (ctxu_b.defined() && R > 0)
            apply_attn(ctxu_b, "fusion.temp_ultra_attn." + std::to_string(b), "fusion.temp_ultra_attn_scale");
        Tensor expand_b;
        if (vectorize_deep) {
            if (dd_all.defined())
                base_b = base_b + t("fusion.deep_alpha").to(base_b.dtype()) *
                                      dd_all.select(2, b).to(base_b.dtype());
            if (expand_all.defined())
                expand_b = expand_all.select(2, b).to(torch::kFloat32);
        } else if (cfg.fusion.deep_hid > 0) {
            int dh = cfg.fusion.deep_hid;
            vector<Tensor> parts;
            parts.push_back(z);
            parts.push_back(retr.select(3, b).to(z.dtype()));
            parts.push_back(core_logits.select(2, b).unsqueeze(-1).to(z.dtype()));
            parts.push_back(mask.unsqueeze(-1).to(z.dtype()));
            parts.push_back(p.to(z.dtype()));
            if (ctx_b.defined()) parts.push_back(ctx_b.to(z.dtype()));
            if (ctxw_b.defined()) parts.push_back(ctxw_b.to(z.dtype()));
            if (ctxu_b.defined()) parts.push_back(ctxu_b.to(z.dtype()));
            if (has("fusion.deep_long_proj.weight")) parts.push_back(deep_long.to(z.dtype()));
            auto fd_base = ln(torch::cat(parts, -1), "fusion.deep_net.0");
            fd_base = torch::gelu(lin(fd_base, "fusion.deep_net.1"));
            fd_base = torch::gelu(lin(fd_base, "fusion.deep_net.3"));
            fd_base = torch::gelu(lin(fd_base, "fusion.deep_net.5"));
            auto dd = (fd_base * t("fusion.deep_out_w").select(0, b).to(fd_base.dtype())
                                  .reshape({1, 1, dh})).sum(-1) +
                      t("fusion.deep_out_b").select(0, b).to(fd_base.dtype());
            dd = 4.0f * torch::tanh(dd.to(torch::kFloat32) / 4.0f);
            base_b = base_b + t("fusion.deep_alpha").to(base_b.dtype()) *
                                  dd.to(base_b.dtype());
            if (cfg.fusion.deep_expand_blocks > 0 ||
                has("fusion.deep_expand_out.weight")) {
                auto fd_exp = fd_base;
                if (cfg.fusion.deep_expand_hex > 0 &&
                    has("fusion.deep_expand_enc_bit.weight")) {
                    auto bf = byte_hex_features(input_bits, p, b);
                    auto eb = lin(bf[0].to(fd_exp.dtype()), "fusion.deep_expand_enc_bit");
                    auto eh = lin(bf[1].to(fd_exp.dtype()), "fusion.deep_expand_enc_hex");
                    Tensor byte_feat = bf[2];
                    int64_t bdim = t("fusion.deep_expand_enc_byte.weight").size(1);
                    if (byte_feat.size(-1) > bdim)
                        byte_feat = byte_feat.slice(-1, 0, bdim);
                    auto ey = lin(byte_feat.to(fd_exp.dtype()), "fusion.deep_expand_enc_byte");
                    auto scales = t("fusion.deep_expand_enc_scale");
                    auto sb = scales.select(0, 0).reshape({1, 1, dh}).to(fd_exp.dtype());
                    auto sh = scales.select(0, 1).reshape({1, 1, dh}).to(fd_exp.dtype());
                    auto sy = scales.select(0, 2).reshape({1, 1, dh}).to(fd_exp.dtype());
                    fd_exp = fd_exp + (eb * sb + eh * sh + ey * sy).to(fd_exp.dtype());
                }
                if (state_h.defined())
                    fd_exp = fd_exp + state_h.to(fd_exp.dtype());
                for (int bi = 0; bi < cfg.fusion.deep_expand_blocks; ++bi) {
                    string ep = "fusion.deep_expand." + std::to_string(bi);
                    if (cfg.fusion.deep_expand_arch == "symbiotic") {
                        auto x = ln(fd_exp, ep + ".norm");
                        auto gate = torch::sigmoid(lin(x, ep + ".gate"));
                        auto v = lin_nb(x, ep + ".w13");
                        auto vparts = v.chunk(2, -1);
                        auto h = lin_nb(torch::silu(vparts[0]) * vparts[1], ep + ".w2");
                        auto sc = t(ep + ".layer_scale").reshape({1, 1, dh}).to(h.dtype());
                        fd_exp = fd_exp + gate.to(h.dtype()) * sc * h;
                    } else {
                        auto y = ln(fd_exp, ep + ".norm");
                        y = torch::gelu(lin(y, ep + ".fc1"));
                        y = lin(y, ep + ".fc2");
                        fd_exp = fd_exp + y;
                    }
                }
                if (has("fusion.deep_expand_out.weight")) {
                    auto eb = (fd_exp * t("fusion.deep_expand_out.weight")
                                         .select(0, b).reshape({1, 1, dh})
                                         .to(fd_exp.dtype())).sum(-1) +
                              t("fusion.deep_expand_out.bias").select(0, b).to(fd_exp.dtype());
                    expand_b = eb.to(torch::kFloat32);
                }
            }
        }
        if (cfg.fusion.use_bayes_fusion) {
            auto bw = torch::softmax(t("fusion.bayes_weights").select(0, b).to(torch::kFloat32), 0);
            auto p_base = torch::sigmoid(base_b.to(torch::kFloat32));
            auto p_core = torch::sigmoid(core_logits.select(2, b).to(torch::kFloat32));
            auto mf = mask.to(torch::kFloat32);
            auto num = bw.select(0, 0) * p_base + bw.select(0, 1) * p_core;
            auto den = bw.select(0, 0) + bw.select(0, 1) + torch::zeros_like(mf);
            if (R > 0) {
                auto pr = torch::sigmoid(retr.select(3, b).to(torch::kFloat32));
                auto bw2 = bw.slice(0, 2, 2 + R).reshape({1, 1, R});
                num = num + (pr * mf.unsqueeze(-1) * bw2).sum(-1);
                den = den + mf * bw.slice(0, 2, 2 + R).sum();
            }
            auto pm = (num / den.clamp_min(1e-9f)).clamp(1e-6f, 1.0f - 1e-6f);
            auto lb = torch::log(pm / (1.0f - pm));
            base_b = base_b + t("fusion.bayes_alpha").select(0, b).to(torch::kFloat32) *
                                  (lb - base_b.to(torch::kFloat32));
        }
        if (expand_b.defined()) base_b = base_b + expand_b.to(base_b.dtype()) * xscale;
        if (hier_logits.defined())
            base_b = base_b + hier_logits.select(2, b).to(base_b.dtype());
        if (concept_logits.defined())
            base_b = base_b + concept_logits.select(2, b).to(base_b.dtype());
        if (collapse_logits.defined())
            base_b = base_b + collapse_logits.select(2, b).to(base_b.dtype());
        if (state_head.defined())
            base_b = base_b + state_head.select(2, b).to(base_b.dtype());
        if (have_sp && sp.bit_logits.defined())
            base_b = base_b + sp.bit_logits.select(2, b).to(base_b.dtype()) * xscale;
        outs.push_back(base_b);
    }
    auto stacked = torch::stack(outs, -1);
    if (reason_out && have_sp && sp.reason.defined())
        *reason_out = sp.reason;
    if (monitor_out && have_sp && sp.monitor_lanes.defined())
        *monitor_out = sp.monitor_lanes;
    if (meta_g_out && have_sp && sp.meta_g.defined())
        *meta_g_out = sp.meta_g;
    if (pi_out && have_sp && sp.template_pi.defined())
        *pi_out = sp.template_pi;
    auto pf_out = stacked * t("fusion.final_scale").reshape({1, 1, 8}).to(stacked.dtype()) +
                  t("fusion.final_bias").reshape({1, 1, 8}).to(stacked.dtype());
    if (pf_fus) {
        pfsync(pf_out);
        pf_final = pfclock() - pf_start - pf_pre - pf_temp - pf_deep;
        std::cout << std::setprecision(4)
                  << "V74_FUSION_PHASE T=" << T << " B=" << B
                  << " pre=" << pf_pre << " concept=" << pf_concept
                  << " temp=" << pf_temp
                  << " deep=" << pf_deep << " final=" << pf_final
                  << " total=" << (pf_pre + pf_temp + pf_deep + pf_final) << "\n"
                  << std::flush;
    }
    return pf_out;
}

Tensor V74Model::defmem_read(const Tensor& h_core, const Tensor& target_bits,
                             const string& p, const DefMemCfg& dc) const {
    int B = h_core.size(0), T = h_core.size(1);
    if (dc.slots <= 0) return torch::zeros({B, T, 8}, h_core.options());
    auto valid = t(p + ".slot_used") > 0;
    int k_valid = 0;
    bool sg_nonzero = false;
    int concept_count = 0;
    auto kv_it = defmem_kvalid_cache.find(p);
    if (kv_it != defmem_kvalid_cache.end()) {
        k_valid = (int)kv_it->second;
        sg_nonzero = defmem_sg_cache[p];
        concept_count = (int)defmem_concept_cache[p];
    } else {
        k_valid = (int)valid.sum().item<int64_t>();
        sg_nonzero = t(p + ".superpos_gates").abs().sum().item<float>() > 0.0f;
        if (dc.concept_capacity > 0)
            concept_count = (int)(t(p + ".concept_used") > 0).sum().item<int64_t>();
        defmem_kvalid_cache[p] = k_valid;
        defmem_sg_cache[p] = sg_nonzero;
        defmem_concept_cache[p] = concept_count;
    }
    if (k_valid <= 0) return torch::zeros({B, T, 8}, h_core.options());
    int k_eff = std::min(dc.topk, std::min(dc.slots, k_valid));
    auto hf = h_core.to(torch::kFloat32);
    auto q_raw = l2norm(lin_nb(hf, p + ".query_proj"), -1);
    auto q_all = q_raw;
    auto sg = t(p + ".superpos_gates");
    auto cs = q_raw.cumsum(1);
    auto pos = torch::arange(1, T + 1, q_raw.options()).reshape({1, T, 1});
    for (int gi = 0; gi < 3; ++gi) {
        int w = (gi == 0 ? 8 : (gi == 1 ? 32 : 128));
        Tensor ma;
        if (T <= w) {
            ma = cs / pos;
        } else {
            auto shifted = cs.clone();
            shifted.slice(1, 0, w).fill_(0.0f);
            auto prev = cs.slice(1, 0, T - w);
            shifted.slice(1, w, T).copy_(shifted.slice(1, w, T) - prev);
            ma = shifted / pos.clamp_max((float)w);
        }
        q_all = q_all + sg.select(0, gi) * ma;
    }
    if (sg_nonzero) q_all = l2norm(q_all, -1);
    auto keys = l2norm(t(p + ".keys").to(torch::kFloat32), -1);
    auto vals = t(p + ".values").to(torch::kFloat32);
    auto temp = torch::exp(t(p + ".log_temp").clamp(-2.0f, 5.0f));
    auto gate = t(p + ".read_gate").reshape({1, 1, 8}).to(torch::kFloat32);
    auto u_scale = t(p + ".unknown_mix");
    bool concept_on = dc.concept_capacity > 0 && concept_count > 0;
    auto cvalid = concept_on ? (t(p + ".concept_used") > 0) : Tensor();
    auto ck = concept_on ? l2norm(t(p + ".concept_keys").to(torch::kFloat32), -1) : Tensor();
    auto temp_c = concept_on ? torch::exp(t(p + ".concept_log_temp").clamp(-2.0f, 5.0f)) : Tensor();
    auto cgate = concept_on ? t(p + ".concept_gate").reshape({1, 1, 8}).to(torch::kFloat32) : Tensor();
    int C = dc.concept_capacity;
    vector<Tensor> outs;
    int chunk = std::max(1, dc.chunk);
    for (int s = 0; s < T; s += chunk) {
        int e = std::min(T, s + chunk);
        int tlen = e - s;
        auto hc = hf.slice(1, s, e);
        auto scores = torch::matmul(q_all.slice(1, s, e), keys.t()).to(torch::kFloat32) * temp;
        if (k_eff < dc.slots) {
            auto ok = valid.reshape({1, 1, dc.slots});
            scores = torch::where(ok, scores, torch::full_like(scores, -30000.0f));
        }
        auto top = scores.topk(k_eff, -1);
        auto topv = std::get<0>(top);
        auto topi = std::get<1>(top);
        auto w = torch::softmax(topv.to(torch::kFloat32), -1);
        auto selected = vals.index_select(0, topi.reshape({-1}))
                            .reshape({B, tlen, k_eff, dc.value_dim});
        auto bl = (w.unsqueeze(-1) * selected).sum(-2);
        auto bit = byte_logits_to_bit_logits(bl, target_bits.slice(1, s, e));
        auto conf = std::get<0>(w.max(-1));
        auto ent = -(w.clamp_min(1e-12f) * w.clamp_min(1e-12f).log()).sum(-1) /
                   (float)std::log((double)std::max(1, k_eff));
        Tensor margin;
        if (k_eff > 1) {
            auto top2 = std::get<0>(w.topk(2, -1));
            margin = top2.select(2, 0) - top2.select(2, 1);
        } else margin = conf;
        auto rawsim_top = topv.select(2, 0).to(torch::kFloat32) / temp;
        Tensor pknown, punk;
        if (concept_on) {
            auto csco = torch::matmul(q_all.slice(1, s, e), ck.t()).to(torch::kFloat32) * temp_c;
            csco = torch::where(cvalid.reshape({1, 1, C}), csco,
                                torch::full_like(csco, -30000.0f));
            auto cu = lin(hc, p + ".concept_unknown_proj").squeeze(-1) +
                      t(p + ".concept_unknown_logit");
            auto pcat = torch::softmax(torch::cat({csco, cu.unsqueeze(-1)}, -1), -1);
            pknown = pcat.slice(2, 0, C);
            punk = pcat.select(2, C);
        }
        auto u_scale_raw = u_scale + (u_scale.clamp(0.0f, 1.0f) - u_scale);
        auto nov = t(p + ".novelty_conf_scale") * (conf - 0.25f) +
                   t(p + ".novelty_sim_scale") * (topv.select(2, 0).to(torch::kFloat32) - 0.5f) +
                   t(p + ".novelty_entropy_scale") * (ent - 0.5f) +
                   t(p + ".novelty_margin_scale") * (margin - 0.25f) +
                   t(p + ".novelty_rawsim_scale") * (rawsim_top - 0.5f);
        if (concept_on) nov = nov + t(p + ".novelty_concept_scale") * (punk - 0.5f);
        auto u = u_scale_raw * torch::sigmoid(lin(hc, p + ".unknown_proj").squeeze(-1) + nov);
        auto ubyte = t(p + ".unknown_value").to(torch::kFloat32)
                         .reshape({1, 1, dc.value_dim})
                         .expand({B, tlen, dc.value_dim});
        auto ubit = byte_logits_to_bit_logits(ubyte, target_bits.slice(1, s, e));
        bit = bit + u.unsqueeze(-1) * (ubit - bit);
        auto trust_logit = lin(hc, p + ".trust_proj").squeeze(-1) +
                           topv.select(2, 0).to(torch::kFloat32) * t(p + ".sim_scale") +
                           t(p + ".sim_bias");
        auto trust = torch::sigmoid(trust_logit).unsqueeze(-1);
        auto res = bit * (gate * trust).to(bit.dtype());
        if (concept_on) {
            auto cid = t(p + ".slot_concept")
                           .index_select(0, topi.reshape({-1}))
                           .reshape({B, tlen, k_eff}).to(torch::kLong);
            auto validc = (cid >= 0) & (cid < C);
            auto cid_safe = cid.clamp(0, std::max(0, C - 1));
            auto pc = pknown.gather(2, cid_safe);
            auto wc = w * pc * validc.to(w.dtype());
            auto denom = wc.sum(-1, true).clamp_min(1e-9f);
            auto wcn = wc / denom;
            auto blc = (wcn.unsqueeze(-1) * selected).sum(-2);
            auto bitc = byte_logits_to_bit_logits(blc, target_bits.slice(1, s, e));
            auto cconf_raw = std::get<0>(pknown.max(-1));
            auto tc = std::get<0>(pknown.topk(std::min(4, C), -1));
            auto cconf = tc.select(2, 0) / tc.sum(-1).clamp_min(1e-12f);
            auto ctrust_logit = lin(hc, p + ".concept_trust_proj").squeeze(-1) +
                                cconf_raw * t(p + ".concept_sim_scale") +
                                t(p + ".concept_sim_bias");
            auto ctrust = torch::sigmoid(ctrust_logit).unsqueeze(-1);
            auto rc = bitc * (1.0f - punk.unsqueeze(-1)) * (cgate * ctrust).to(bitc.dtype());
            res = res + rc;
        }
        outs.push_back(res);
    }
    if (outs.empty()) return torch::zeros({B, T, 8}, h_core.options());
    return torch::cat(outs, 1).to(h_core.dtype());
}

Tensor V74Model::lex_read(const Tensor& h_core, const Tensor& target_bits) const {
    int B = h_core.size(0), T = h_core.size(1);
    if (cfg.lex.concepts <= 0) return torch::zeros({B, T, 8}, h_core.options());
    const string p = "definition_lexicon";
    int C = cfg.lex.concepts, P = cfg.lex.members, K = cfg.lex.key_dim;
    auto used = t(p + ".concept_used") > 0;
    int n_used = (int)used.sum().item<int64_t>();
    if (n_used <= 0) return torch::zeros({B, T, 8}, h_core.options());
    auto gate = t(p + ".read_gate").reshape({1, 1, 8}).to(torch::kFloat32);
    if (gate.abs().max().item<float>() == 0.0f)
        return torch::zeros({B, T, 8}, h_core.options());
    auto hf = h_core.to(torch::kFloat32);
    auto q_raw = l2norm(lin_nb(hf, p + ".query_proj"), -1);
    auto ck = l2norm(t(p + ".concept_keys").to(torch::kFloat32), -1);
    auto temp_c = torch::exp(t(p + ".log_temp").clamp(-2.0f, 5.0f));
    auto temp_m = torch::exp(t(p + ".member_log_temp").clamp(-2.0f, 5.0f));
    int top_c_k = std::min(cfg.lex.top_concepts, std::max(1, n_used));
    int top_m_k = std::max(1, cfg.lex.top_members);
    vector<Tensor> outs;
    int chunk = std::max(1, cfg.lex.chunk);
    for (int s = 0; s < T; s += chunk) {
        int e = std::min(T, s + chunk);
        int tlen = e - s;
        auto hc = hf.slice(1, s, e);
        auto q = q_raw.slice(1, s, e);
        auto cs = torch::matmul(q, ck.t()).to(torch::kFloat32) * temp_c;
        if (n_used < C)
            cs = torch::where(used.reshape({1, 1, C}), cs, torch::full_like(cs, -30000.0f));
        auto cu = lin(hc, p + ".concept_unknown_proj").squeeze(-1) +
                  t(p + ".concept_unknown_logit");
        auto topc = cs.topk(top_c_k, -1);
        auto top_cs = std::get<0>(topc);
        auto top_ci = std::get<1>(topc);
        auto lse_c = logsumexp_last(cs);
        auto lda = torch::stack(vector<Tensor>{lse_c, cu}, -1);
        auto log_denom = logsumexp_last(lda);
        auto top_pc = torch::exp(top_cs - log_denom.unsqueeze(-1));
        auto punk = torch::exp(cu - log_denom);
        auto cconf_raw = top_pc.select(2, 0);
        auto flat_ti = top_ci.reshape({-1});
        auto mk = t(p + ".member_keys").index_select(0, flat_ti)
                      .reshape({B, tlen, top_c_k, P, K}).to(torch::kFloat32);
        mk = l2norm(mk, -1);
        auto mv = t(p + ".member_valid").index_select(0, flat_ti)
                      .reshape({B, tlen, top_c_k, P}) > 0;
        auto ms = (mk * q.unsqueeze(2).unsqueeze(3)).sum(-1) * temp_m;
        ms = torch::where(mv, ms, torch::full_like(ms, -30000.0f));
        int flat_n = top_c_k * P;
        auto flat_scores = ms.reshape({B, tlen, flat_n});
        int km = std::min(top_m_k, flat_n);
        auto mtop = flat_scores.topk(km, -1);
        auto top_ms = std::get<0>(mtop);
        auto top_idx = std::get<1>(mtop);
        auto w = torch::softmax(top_ms.to(torch::kFloat32), -1);
        auto flat_targets = t(p + ".member_targets").index_select(0, flat_ti)
                                .reshape({B, tlen, top_c_k, P}).to(torch::kFloat32)
                                .reshape({B, tlen, flat_n});
        auto flat_valid = mv.reshape({B, tlen, flat_n});
        auto sel_target = flat_targets.gather(2, top_idx);
        auto sel_valid = flat_valid.gather(2, top_idx).to(torch::kFloat32);
        auto sel_k = (top_idx.to(torch::kFloat32) / (float)P).to(torch::kLong);
        auto sel_pc = top_pc.gather(2, sel_k);
        auto wc = w * sel_pc * sel_valid;
        auto denom = wc.sum(-1, true).clamp_min(1e-9f);
        auto wcn = wc / denom;
        auto bl = torch::zeros({B, tlen, 256}, hc.options());
        auto tgt_idx = sel_target.clamp(0, 255).to(torch::kLong);
        bl.scatter_add_(2, tgt_idx, (wcn * 4.0f).to(bl.dtype()));
        auto bit = byte_logits_to_bit_logits(bl, target_bits.slice(1, s, e));
        auto trust_logit = lin(hc, p + ".trust_proj").squeeze(-1) +
                           cconf_raw * t(p + ".sim_scale") + t(p + ".sim_bias");
        auto trust = torch::sigmoid(trust_logit).unsqueeze(-1);
        auto res = bit * (1.0f - punk.unsqueeze(-1)) * (gate * trust).to(bit.dtype());
        outs.push_back(res);
    }
    if (outs.empty()) return torch::zeros({B, T, 8}, h_core.options());
    return torch::cat(outs, 1).to(h_core.dtype());
}

vector<std::pair<Tensor, Tensor>> V74Model::defmem_prepare_single(
    const Tensor& h_core, const string& p, const DefMemCfg& dc) const {
    vector<std::pair<Tensor, Tensor>> comps;
    if (dc.slots <= 0) return comps;
    auto valid = t(p + ".slot_used") > 0;
    int k_valid = (int)valid.sum().item<int64_t>();
    if (k_valid <= 0) return comps;
    int k_eff = std::min(dc.topk, std::min(dc.slots, k_valid));
    auto hf = h_core.to(torch::kFloat32);
    if (hf.dim() == 2) hf = hf.unsqueeze(1);
    if (hf.size(0) != 1 || hf.size(1) != 1)
        throw std::runtime_error("defmem_prepare_single expects [1,1,D]");
    auto q_raw = l2norm(lin_nb(hf, p + ".query_proj"), -1);
    auto q_all = q_raw;
    auto sg = t(p + ".superpos_gates");
    auto cs = q_raw.cumsum(1);
    auto pos = torch::arange(1, 2, q_raw.options()).reshape({1, 1, 1});
    for (int gi = 0; gi < 3; ++gi) {
        int w = (gi == 0 ? 8 : (gi == 1 ? 32 : 128));
        Tensor ma = (1 <= w) ? (cs / pos) : cs;
        q_all = q_all + sg.select(0, gi) * ma;
    }
    if (sg.abs().sum().item<float>() > 0.0f) q_all = l2norm(q_all, -1);
    auto keys = l2norm(t(p + ".keys").to(torch::kFloat32), -1);
    auto vals = t(p + ".values").to(torch::kFloat32);
    auto temp = torch::exp(t(p + ".log_temp").clamp(-2.0f, 5.0f));
    auto gate = t(p + ".read_gate").reshape({1, 1, 8}).to(torch::kFloat32);
    auto u_scale = t(p + ".unknown_mix");
    int concept_count = dc.concept_capacity > 0
                            ? (int)(t(p + ".concept_used") > 0).sum().item<int64_t>()
                            : 0;
    bool concept_on = dc.concept_capacity > 0 && concept_count > 0;
    int C = dc.concept_capacity;
    auto scores = torch::matmul(q_all, keys.t()).to(torch::kFloat32) * temp;
    if (k_eff < dc.slots) {
        auto ok = valid.reshape({1, 1, dc.slots});
        scores = torch::where(ok, scores, torch::full_like(scores, -30000.0f));
    }
    auto top = scores.topk(k_eff, -1);
    auto topv = std::get<0>(top);
    auto topi = std::get<1>(top);
    auto w = torch::softmax(topv.to(torch::kFloat32), -1);
    auto selected = vals.index_select(0, topi.reshape({-1}))
                        .reshape({1, 1, k_eff, dc.value_dim});
    auto bl = (w.unsqueeze(-1) * selected).sum(-2);
    auto conf = std::get<0>(w.max(-1));
    auto ent = -(w.clamp_min(1e-12f) * w.clamp_min(1e-12f).log()).sum(-1) /
               (float)std::log((double)std::max(1, k_eff));
    Tensor margin;
    if (k_eff > 1) {
        auto top2 = std::get<0>(w.topk(2, -1));
        margin = top2.select(2, 0) - top2.select(2, 1);
    } else margin = conf;
    auto rawsim_top = topv.select(2, 0).to(torch::kFloat32) / temp;
    Tensor pknown, punk;
    if (concept_on) {
        auto cvalid = t(p + ".concept_used") > 0;
        auto ck = l2norm(t(p + ".concept_keys").to(torch::kFloat32), -1);
        auto temp_c = torch::exp(t(p + ".concept_log_temp").clamp(-2.0f, 5.0f));
        auto csco = torch::matmul(q_all, ck.t()).to(torch::kFloat32) * temp_c;
        csco = torch::where(cvalid.reshape({1, 1, C}), csco,
                            torch::full_like(csco, -30000.0f));
        auto cu = lin(hf, p + ".concept_unknown_proj").squeeze(-1) +
                  t(p + ".concept_unknown_logit");
        auto pcat = torch::softmax(torch::cat({csco, cu.unsqueeze(-1)}, -1), -1);
        pknown = pcat.slice(2, 0, C);
        punk = pcat.select(2, C);
    }
    auto u_scale_raw = u_scale + (u_scale.clamp(0.0f, 1.0f) - u_scale);
    auto nov = t(p + ".novelty_conf_scale") * (conf - 0.25f) +
               t(p + ".novelty_sim_scale") * (topv.select(2, 0).to(torch::kFloat32) - 0.5f) +
               t(p + ".novelty_entropy_scale") * (ent - 0.5f) +
               t(p + ".novelty_margin_scale") * (margin - 0.25f) +
               t(p + ".novelty_rawsim_scale") * (rawsim_top - 0.5f);
    if (concept_on) nov = nov + t(p + ".novelty_concept_scale") * (punk - 0.5f);
    auto u = u_scale_raw * torch::sigmoid(lin(hf, p + ".unknown_proj").squeeze(-1) + nov);
    auto ubyte = t(p + ".unknown_value").to(torch::kFloat32)
                     .reshape({1, 1, dc.value_dim});
    auto trust_logit = lin(hf, p + ".trust_proj").squeeze(-1) +
                       topv.select(2, 0).to(torch::kFloat32) * t(p + ".sim_scale") +
                       t(p + ".sim_bias");
    auto trust = torch::sigmoid(trust_logit).unsqueeze(-1);
    auto gt = (gate * trust).to(torch::kFloat32);
    comps.push_back({bl.to(torch::kFloat32),
                     ((1.0f - u).unsqueeze(-1) * gt).to(torch::kFloat32)});
    comps.push_back({ubyte.to(torch::kFloat32),
                     (u.unsqueeze(-1) * gt).to(torch::kFloat32)});
    if (concept_on) {
        auto cgate = t(p + ".concept_gate").reshape({1, 1, 8}).to(torch::kFloat32);
        auto cid = t(p + ".slot_concept")
                       .index_select(0, topi.reshape({-1}))
                       .reshape({1, 1, k_eff}).to(torch::kLong);
        auto validc = (cid >= 0) & (cid < C);
        auto cid_safe = cid.clamp(0, std::max(0, C - 1));
        auto pc = pknown.gather(2, cid_safe);
        auto wc = w * pc * validc.to(w.dtype());
        auto denom = wc.sum(-1, true).clamp_min(1e-9f);
        auto wcn = wc / denom;
        auto blc = (wcn.unsqueeze(-1) * selected).sum(-2);
        auto cconf_raw = std::get<0>(pknown.max(-1));
        auto tc = std::get<0>(pknown.topk(std::min(4, C), -1));
        auto cconf = tc.select(2, 0) / tc.sum(-1).clamp_min(1e-12f);
        auto ctrust_logit = lin(hf, p + ".concept_trust_proj").squeeze(-1) +
                            cconf_raw * t(p + ".concept_sim_scale") +
                            t(p + ".concept_sim_bias");
        auto ctrust = torch::sigmoid(ctrust_logit).unsqueeze(-1);
        comps.push_back({blc.to(torch::kFloat32),
                         ((1.0f - punk).unsqueeze(-1) *
                          (cgate * ctrust).to(torch::kFloat32)).to(torch::kFloat32)});
    }
    return comps;
}

vector<std::pair<Tensor, Tensor>> V74Model::lex_prepare_single(
    const Tensor& h_core) const {
    vector<std::pair<Tensor, Tensor>> comps;
    if (cfg.lex.concepts <= 0) return comps;
    const string p = "definition_lexicon";
    int C = cfg.lex.concepts, P = cfg.lex.members, K = cfg.lex.key_dim;
    auto used = t(p + ".concept_used") > 0;
    int n_used = (int)used.sum().item<int64_t>();
    if (n_used <= 0) return comps;
    auto gate = t(p + ".read_gate").reshape({1, 1, 8}).to(torch::kFloat32);
    if (gate.abs().max().item<float>() == 0.0f) return comps;
    auto hf = h_core.to(torch::kFloat32);
    if (hf.dim() == 2) hf = hf.unsqueeze(1);
    if (hf.size(0) != 1 || hf.size(1) != 1)
        throw std::runtime_error("lex_prepare_single expects [1,1,D]");
    auto q = l2norm(lin_nb(hf, p + ".query_proj"), -1);
    auto ck = l2norm(t(p + ".concept_keys").to(torch::kFloat32), -1);
    auto temp_c = torch::exp(t(p + ".log_temp").clamp(-2.0f, 5.0f));
    auto temp_m = torch::exp(t(p + ".member_log_temp").clamp(-2.0f, 5.0f));
    int top_c_k = std::min(cfg.lex.top_concepts, std::max(1, n_used));
    int top_m_k = std::max(1, cfg.lex.top_members);
    auto cs = torch::matmul(q, ck.t()).to(torch::kFloat32) * temp_c;
    if (n_used < C)
        cs = torch::where(used.reshape({1, 1, C}), cs, torch::full_like(cs, -30000.0f));
    auto cu = lin(hf, p + ".concept_unknown_proj").squeeze(-1) +
              t(p + ".concept_unknown_logit");
    auto topc = cs.topk(top_c_k, -1);
    auto top_cs = std::get<0>(topc);
    auto top_ci = std::get<1>(topc);
    auto lse_c = logsumexp_last(cs);
    auto lda = torch::stack(vector<Tensor>{lse_c, cu}, -1);
    auto log_denom = logsumexp_last(lda);
    auto top_pc = torch::exp(top_cs - log_denom.unsqueeze(-1));
    auto punk = torch::exp(cu - log_denom);
    auto cconf_raw = top_pc.select(2, 0);
    auto flat_ti = top_ci.reshape({-1});
    auto mk = t(p + ".member_keys").index_select(0, flat_ti)
                  .reshape({1, 1, top_c_k, P, K}).to(torch::kFloat32);
    mk = l2norm(mk, -1);
    auto mv = t(p + ".member_valid").index_select(0, flat_ti)
                  .reshape({1, 1, top_c_k, P}) > 0;
    auto ms = (mk * q.unsqueeze(2).unsqueeze(3)).sum(-1) * temp_m;
    ms = torch::where(mv, ms, torch::full_like(ms, -30000.0f));
    int flat_n = top_c_k * P;
    auto flat_scores = ms.reshape({1, 1, flat_n});
    int km = std::min(top_m_k, flat_n);
    auto mtop = flat_scores.topk(km, -1);
    auto top_ms = std::get<0>(mtop);
    auto top_idx = std::get<1>(mtop);
    auto w = torch::softmax(top_ms.to(torch::kFloat32), -1);
    auto flat_targets = t(p + ".member_targets").index_select(0, flat_ti)
                            .reshape({1, 1, top_c_k, P}).to(torch::kFloat32)
                            .reshape({1, 1, flat_n});
    auto flat_valid = mv.reshape({1, 1, flat_n});
    auto sel_target = flat_targets.gather(2, top_idx);
    auto sel_valid = flat_valid.gather(2, top_idx).to(torch::kFloat32);
    auto sel_k = (top_idx.to(torch::kFloat32) / (float)P).to(torch::kLong);
    auto sel_pc = top_pc.gather(2, sel_k);
    auto wc = w * sel_pc * sel_valid;
    auto denom = wc.sum(-1, true).clamp_min(1e-9f);
    auto wcn = wc / denom;
    auto bl = torch::zeros({1, 1, 256}, hf.options());
    auto tgt_idx = sel_target.clamp(0, 255).to(torch::kLong);
    bl.scatter_add_(2, tgt_idx, (wcn * 4.0f).to(bl.dtype()));
    auto trust_logit = lin(hf, p + ".trust_proj").squeeze(-1) +
                       cconf_raw * t(p + ".sim_scale") + t(p + ".sim_bias");
    auto trust = torch::sigmoid(trust_logit).unsqueeze(-1);
    auto scale = ((1.0f - punk).unsqueeze(-1) *
                  (gate * trust).to(torch::kFloat32)).to(torch::kFloat32);
    comps.push_back({bl.to(torch::kFloat32), scale});
    return comps;
}

vector<std::pair<Tensor, Tensor>> V74Model::prepare_generation_reads(
    const Tensor& h_core) const {
    vector<std::pair<Tensor, Tensor>> comps;
    auto add = [&](vector<std::pair<Tensor, Tensor>> c) {
        for (auto& x : c) comps.push_back(std::move(x));
    };
    add(defmem_prepare_single(h_core, "definition_memory", cfg.dm1));
    add(defmem_prepare_single(h_core, "definition_memory2", cfg.dm2));
    if (!concept_param_backed()) add(lex_prepare_single(h_core));
    return comps;
}

Tensor V74Model::eval_read_components(
    const vector<std::pair<Tensor, Tensor>>& comps,
    const Tensor& prefix_bits) const {
    int K = (int)prefix_bits.size(0);
    auto acc = torch::zeros({K, 1, 8},
                            torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    if (comps.empty()) return acc;
    for (const auto& c : comps) {
        auto bl = c.first.to(torch::kFloat32);
        auto sc = c.second.to(torch::kFloat32);
        if (bl.size(0) == 1 && K > 1)
            bl = bl.expand({K, bl.size(1), bl.size(2)}).contiguous();
        if (sc.size(0) == 1 && K > 1)
            sc = sc.expand({K, sc.size(1), sc.size(2)}).contiguous();
        auto bit = byte_logits_to_bit_logits(bl, prefix_bits.to(torch::kFloat32));
        acc = acc + bit * sc.to(bit.device());
    }
    return acc;
}

static Tensor v74_stable_sort_by_writes(const Tensor& slot_writes,
                                        const Tensor& order) {
    auto sw = slot_writes.to(torch::kCPU).to(torch::kFloat64).contiguous();
    auto eo = order.to(torch::kCPU).to(torch::kLong).contiguous();
    const double* sp = sw.data_ptr<double>();
    const int64_t* ep = eo.data_ptr<int64_t>();
    int64_t n = eo.numel();
    vector<int64_t> idx(ep, ep + n);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int64_t a, int64_t b) { return sp[a] < sp[b]; });
    return torch::from_blob(idx.data(), {n},
                            torch::TensorOptions().dtype(torch::kLong))
        .clone().to(slot_writes.device());
}

int64_t V74Model::defmem_evict_unprotected_slots(const string& p, const DefMemCfg& dc,
                                                 int64_t count, int64_t max_writes) {
    clear_defmem_host_cache();
    if (count <= 0 || dc.slots <= 0) return 0;
    torch::NoGradGuard ng;
    auto& su = W.at(p + ".slot_used");
    auto& sw = W.at(p + ".slot_writes");
    auto& sp = W.at(p + ".slot_protected");
    auto eligible = ((su > 0) & (sp <= 0)).nonzero().reshape({-1});
    if (max_writes >= 0 && eligible.numel() > 0) {
        auto keep = sw.index_select(0, eligible) <= (float)max_writes;
        eligible = eligible.index_select(0, keep.nonzero().reshape({-1}));
    }
    if (eligible.numel() <= 0) return 0;
    auto sorted = v74_stable_sort_by_writes(sw, eligible);
    int64_t k = std::min<int64_t>(count, sorted.numel());
    auto idx = sorted.slice(0, 0, k);
    W.at(p + ".keys").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".values").data().index_fill_(0, idx, 0.0f);
    su.data().index_fill_(0, idx, 0.0f);
    sw.data().index_fill_(0, idx, 0.0f);
    sp.data().index_fill_(0, idx, 0.0f);
    if (dc.concept_capacity > 0 && has(p + ".slot_concept"))
        W.at(p + ".slot_concept").data().index_fill_(0, idx, -1.0f);
    return k;
}

int64_t V74Model::defmem_evict_unprotected_concept(const string& p,
                                                   const DefMemCfg& dc) {
    clear_defmem_host_cache();
    if (dc.concept_capacity <= 0) return -1;
    torch::NoGradGuard ng;
    auto cu = W.at(p + ".concept_used").to(torch::kCPU, torch::kFloat32).contiguous();
    auto sc = W.at(p + ".slot_concept").to(torch::kCPU, torch::kFloat32).contiguous();
    auto spr = W.at(p + ".slot_protected").to(torch::kCPU, torch::kFloat32).contiguous();
    auto sw = W.at(p + ".slot_writes").to(torch::kCPU, torch::kFloat32).contiguous();
    const float* cup = cu.data_ptr<float>();
    const float* scp = sc.data_ptr<float>();
    const float* sprp = spr.data_ptr<float>();
    const float* swp = sw.data_ptr<float>();
    int64_t C = cu.numel(), S = sc.numel();
    int64_t best = -1;
    double best_score = 0.0;
    for (int64_t cid = 0; cid < C; ++cid) {
        if (cup[cid] <= 0.0f) continue;
        bool any = false, prot = false;
        double score = 0.0;
        for (int64_t s = 0; s < S; ++s) {
            if (scp[s] == (float)cid) {
                any = true;
                if (sprp[s] > 0.0f) prot = true;
                score += swp[s];
            }
        }
        if (!any) {
            W.at(p + ".concept_used").data().index_fill_(
                0, torch::tensor({cid}, torch::TensorOptions().dtype(torch::kLong)).to(dev), 0.0f);
            W.at(p + ".concept_keys").data().index_fill_(
                0, torch::tensor({cid}, torch::TensorOptions().dtype(torch::kLong)).to(dev), 0.0f);
            return cid;
        }
        if (prot) continue;
        if (best < 0 || score < best_score) { best = cid; best_score = score; }
    }
    if (best < 0) return -1;
    vector<int64_t> idxv;
    for (int64_t s = 0; s < S; ++s)
        if (scp[s] == (float)best) idxv.push_back(s);
    vector<int64_t> cidv = {best};
    auto idx = torch::from_blob(idxv.data(), {(int64_t)idxv.size()},
                                torch::TensorOptions().dtype(torch::kLong)).clone().to(dev);
    auto cidt = torch::from_blob(cidv.data(), {1},
                                 torch::TensorOptions().dtype(torch::kLong)).clone().to(dev);
    W.at(p + ".keys").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".values").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".slot_used").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".slot_writes").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".slot_protected").data().index_fill_(0, idx, 0.0f);
    W.at(p + ".slot_concept").data().index_fill_(0, idx, -1.0f);
    W.at(p + ".concept_keys").data().index_fill_(0, cidt, 0.0f);
    W.at(p + ".concept_used").data().index_fill_(0, cidt, 0.0f);
    return best;
}

int64_t V74Model::defmem_write_entries(const string& p, const DefMemCfg& dc,
                                       const Tensor& h_core, const Tensor& targets,
                                       float target_strength, float eta,
                                       int64_t max_entries, bool protect,
                                       int64_t concept_id, const string& policy) {
    clear_defmem_host_cache();
    if (dc.slots <= 0) return 0;
    torch::NoGradGuard ng;
    auto h = h_core.reshape({-1, h_core.size(-1)});
    auto y = targets.reshape({-1}).to(torch::kLong);
    if (max_entries >= 0 && max_entries < h.size(0)) {
        h = h.slice(0, 0, max_entries);
        y = y.slice(0, 0, max_entries);
    }
    int64_t n = h.size(0);
    if (n <= 0) return 0;
    auto keys = l2norm(lin_nb(h.to(torch::kFloat32), p + ".query_proj"), -1);
    auto vals = torch::zeros({n, dc.value_dim}, keys.options());
    auto ycol = y.reshape({-1, 1}).to(keys.device());
    vals.scatter_(1, ycol, target_strength);

    auto& slot_used = W.at(p + ".slot_used");
    auto& slot_writes = W.at(p + ".slot_writes");
    auto& slot_protected = W.at(p + ".slot_protected");
    auto& slot_keys = W.at(p + ".keys");
    auto& slot_values = W.at(p + ".values");
    bool have_concept = dc.concept_capacity > 0 && has(p + ".slot_concept");
    auto free = (slot_used <= 0).nonzero().reshape({-1});
    int64_t n_free = std::min<int64_t>(n, free.numel());
    auto evict_base = ((slot_protected <= 0) & (slot_used > 0)).nonzero().reshape({-1});
    auto evict_order = evict_base.numel() > 0
                           ? v74_stable_sort_by_writes(slot_writes, evict_base)
                           : evict_base;
    int64_t written = 0;
    if (n_free > 0) {
        auto idx = free.slice(0, 0, n_free);
        slot_keys.data().index_copy_(0, idx, keys.slice(0, 0, n_free).to(slot_keys.scalar_type()));
        slot_values.data().index_copy_(0, idx, vals.slice(0, 0, n_free).to(slot_values.scalar_type()));
        slot_used.data().index_fill_(0, idx, 1.0f);
        slot_writes.data().index_fill_(0, idx, 1.0f);
        if (protect) slot_protected.data().index_fill_(0, idx, 1.0f);
        if (have_concept && concept_id >= 0)
            W.at(p + ".slot_concept").data().index_fill_(0, idx, (float)concept_id);
        written += n_free;
    }
    int64_t rem = n - n_free;
    if (rem > 0 && policy != "reject" && evict_order.numel() > 0) {
        auto rk = keys.slice(0, n_free, n);
        auto rv = vals.slice(0, n_free, n);
        int64_t used_evict = 0;
        for (int64_t start = 0; start < rem; start += 128) {
            int64_t avail = evict_order.numel() - used_evict;
            if (avail <= 0) break;
            int64_t k = std::min<int64_t>(128, std::min<int64_t>(rem - start, avail));
            auto idx = evict_order.slice(0, used_evict, used_evict + k);
            used_evict += k;
            auto bk = rk.slice(0, start, start + k);
            auto bv = rv.slice(0, start, start + k);
            auto oldk = slot_keys.index_select(0, idx).to(torch::kFloat32);
            auto newk = l2norm((1.0f - eta) * oldk + eta * bk, -1);
            slot_keys.data().index_copy_(0, idx, newk.to(slot_keys.scalar_type()));
            auto oldv = slot_values.index_select(0, idx).to(torch::kFloat32);
            auto newv = (1.0f - eta) * oldv + eta * bv;
            slot_values.data().index_copy_(0, idx, newv.to(slot_values.scalar_type()));
            auto wold = slot_writes.index_select(0, idx).to(torch::kFloat32);
            slot_writes.data().index_copy_(0, idx, wold + 1.0f);
            slot_used.data().index_fill_(0, idx, 1.0f);
            if (protect) slot_protected.data().index_fill_(0, idx, 1.0f);
            if (have_concept && concept_id >= 0)
                W.at(p + ".slot_concept").data().index_fill_(0, idx, (float)concept_id);
            written += k;
        }
    }
    return written;
}

std::pair<int64_t, int64_t> V74Model::defmem_write_definition_sequence(
    const string& p, const DefMemCfg& dc, const Tensor& h_core,
    const Tensor& targets, bool protect, float target_strength, float eta,
    int64_t concept_id, const string& policy, bool evict_concept) {
    clear_defmem_host_cache();
    if (dc.slots <= 0) return {-1, 0};
    int64_t cid = -1;
    if (dc.concept_capacity > 0) {
        cid = concept_id;
        if (cid < 0) {
            auto free = (W.at(p + ".concept_used") <= 0).nonzero().reshape({-1});
            if (free.numel() == 0) {
                if (evict_concept) cid = defmem_evict_unprotected_concept(p, dc);
                if (cid < 0) return {-1, 0};
            } else {
                cid = free[0].item<int64_t>();
            }
        }
    }
    int64_t written = defmem_write_entries(p, dc, h_core, targets, target_strength,
                                           eta, -1, protect,
                                           dc.concept_capacity > 0 ? cid : -1,
                                           policy);
    if (cid >= 0 && written > 0) {
        auto h = h_core.reshape({-1, h_core.size(-1)});
        auto keys = l2norm(lin_nb(h.to(torch::kFloat32), p + ".query_proj"), -1);
        auto k = l2norm(keys.mean(0).unsqueeze(0), -1).squeeze(0);
        auto cidt = torch::tensor({cid}, torch::TensorOptions().dtype(torch::kLong)).to(dev);
        W.at(p + ".concept_keys").data().select(0, cid).copy_(
            k.to(W.at(p + ".concept_keys").scalar_type()));
        W.at(p + ".concept_used").data().index_fill_(0, cidt, 1.0f);
    }
    return {cid, written};
}

std::pair<vector<int64_t>, int64_t> V74Model::lex_write_full_definition(
    const Tensor& h_core, const Tensor& targets, const string& policy,
    int64_t max_concepts) {
    if (cfg.lex.concepts <= 0) return {{}, 0};
    torch::NoGradGuard ng;
    const string p = "definition_lexicon";
    int64_t P = cfg.lex.members, K = cfg.lex.key_dim;
    auto h = h_core.reshape({-1, h_core.size(-1)});
    auto y = targets.reshape({-1}).to(torch::kLong);
    int64_t T = std::min<int64_t>(h.size(0), y.size(0));
    if (T <= 0 || P <= 0) return {{}, 0};
    h = h.slice(0, 0, T);
    y = y.slice(0, 0, T);
    int64_t n_chunks = (T + P - 1) / P;
    if (max_concepts >= 0) n_chunks = std::min(n_chunks, max_concepts);
    auto& concept_used = W.at(p + ".concept_used");
    auto free = (concept_used <= 0).nonzero().reshape({-1});
    int64_t avail = free.numel();
    if (avail <= 0) return {{}, 0};
    if (policy == "reject" && avail < n_chunks) return {{}, 0};
    n_chunks = std::min(n_chunks, avail);
    if (n_chunks <= 0) return {{}, 0};
    auto ids = free.slice(0, 0, n_chunks);
    if ((concept_used.index_select(0, ids) > 0).any().item<bool>())
        throw std::runtime_error("lexicon write attempted to overwrite a used concept");
    auto q = l2norm(lin_nb(h.to(torch::kFloat32), p + ".query_proj"), -1);
    auto keys_pad = torch::zeros({n_chunks, P, K}, q.options());
    auto tgt_pad = torch::full({n_chunks, P}, -1.0f, q.options());
    int64_t used_n = 0;
    for (int64_t ci = 0; ci < n_chunks; ++ci) {
        int64_t lo = ci * P, hi = std::min<int64_t>(T, lo + P), n = hi - lo;
        keys_pad.select(0, ci).narrow(0, 0, n).copy_(q.slice(0, lo, hi));
        tgt_pad.select(0, ci).narrow(0, 0, n).copy_(y.slice(0, lo, hi).to(torch::kFloat32));
        used_n += n;
    }
    auto kn = l2norm(keys_pad, -1);
    auto valid = (tgt_pad >= 0).to(torch::kFloat32);
    auto& member_keys = W.at(p + ".member_keys");
    auto& member_targets = W.at(p + ".member_targets");
    auto& member_valid = W.at(p + ".member_valid");
    auto& concept_keys = W.at(p + ".concept_keys");
    member_keys.data().index_copy_(0, ids, kn.to(member_keys.scalar_type()));
    member_targets.data().index_copy_(0, ids, tgt_pad.to(member_targets.scalar_type()));
    member_valid.data().index_copy_(0, ids, valid.to(member_valid.scalar_type()));
    auto ck = l2norm(kn.mean(1), -1);
    concept_keys.data().index_copy_(0, ids, ck.to(concept_keys.scalar_type()));
    concept_used.data().index_fill_(0, ids, 1.0f);
    auto ids_cpu = ids.to(torch::kCPU).to(torch::kLong).contiguous();
    const int64_t* ip = ids_cpu.data_ptr<int64_t>();
    vector<int64_t> out(ip, ip + ids_cpu.numel());
    return {out, used_n};
}

Tensor V74Model::hier_read(const Tensor& u) const {
    int B = u.size(0), T = u.size(1);
    auto zero = torch::zeros({B, T, 8}, u.options().dtype(torch::kFloat32));
    if (cfg.fusion.deep_expand_hier_units <= 0 ||
        !has("fusion.deep_expand_hier.word_keys") ||
        !has("fusion.deep_expand_hier.read_gate"))
        return zero;
    auto gate = t("fusion.deep_expand_hier.read_gate").to(torch::kFloat32);
    if (!training && gate_is_zero("hier.read_gate", gate)) return zero;
    auto wk = l2norm(t("fusion.deep_expand_hier.word_keys").to(torch::kFloat32), -1);
    auto dk = l2norm(t("fusion.deep_expand_hier.def_keys").to(torch::kFloat32), -1);
    auto mk = l2norm(t("fusion.deep_expand_hier.meta_keys").to(torch::kFloat32), -1);
    auto wv = t("fusion.deep_expand_hier.word_values").to(torch::kFloat32);
    auto dv = t("fusion.deep_expand_hier.def_values").to(torch::kFloat32);
    auto mv = t("fusion.deep_expand_hier.meta_values").to(torch::kFloat32);
    auto temps = torch::exp(t("fusion.deep_expand_hier.log_temps")
                                .to(torch::kFloat32).clamp(-2.0f, 5.0f));
    auto mix = torch::softmax(t("fusion.deep_expand_hier.layer_mix")
                                  .to(torch::kFloat32), 0);
    bool have_valid = has("fusion.deep_expand_hier.unit_valid");
    auto hv = have_valid ? (t("fusion.deep_expand_hier.unit_valid") > 0) : Tensor();
    int64_t N = wk.size(0);
    auto mask_scores = [&](Tensor sc) {
        if (!have_valid) return sc;
        return torch::where(hv.reshape({1, 1, N}), sc, torch::full_like(sc, -30000.0f));
    };
    vector<Tensor> outs;
    int chunk = 128;
    for (int s = 0; s < T; s += chunk) {
        int e = std::min(T, s + chunk);
        int64_t tlen = e - s;
        auto uc = u.slice(1, s, e).to(torch::kFloat32);
        auto q = l2norm(lin(uc, "fusion.deep_expand_hier.q_proj"), -1);
        auto pw = torch::softmax(mask_scores(torch::matmul(q, wk.t()) * temps.select(0, 0)), -1);
        auto cw = torch::matmul(pw, wk);
        auto qd = l2norm(q + lin(cw, "fusion.deep_expand_hier.wd"), -1);
        auto pd = torch::softmax(mask_scores(torch::matmul(qd, dk.t()) * temps.select(0, 1)), -1);
        auto cdk = torch::matmul(pd, dk);
        auto qm = l2norm(qd + lin(cdk, "fusion.deep_expand_hier.dm"), -1);
        auto pm = torch::softmax(mask_scores(torch::matmul(qm, mk.t()) * temps.select(0, 2)), -1);
        auto ow = torch::matmul(pw, wv);
        auto od = torch::matmul(pd, dv);
        auto om = torch::matmul(pm, mv);
        auto res = mix.select(0, 0) * ow + mix.select(0, 1) * od +
                   mix.select(0, 2) * om;
        res = res * gate.reshape({1, 1, 8});
        outs.push_back(res);
    }
    if (outs.empty()) return zero;
    return torch::cat(outs, 1);
}

int64_t V74Model::concept_field_cursor() const {
    string bp = concept_param_backed() ? "fusion.param_field" : "fusion.concept_field";
    if (!has(bp + ".write_cursor")) return 0;
    if (concept_cursor_cache >= 0) return concept_cursor_cache;
    auto c = W.at(bp + ".write_cursor").to(torch::kCPU, torch::kFloat32).contiguous();
    concept_cursor_cache = (int64_t)std::llround(c.data_ptr<float>()[0]);
    return concept_cursor_cache;
}

int64_t V74Model::concept_field_used() const {
    if (concept_param_backed()) return concept_field_cursor();
    string bp = "fusion.concept_field";
    if (!has(bp + ".unit_valid")) return 0;
    return W.at(bp + ".unit_valid").gt(0).sum().item<int64_t>();
}

int64_t V74Model::concept_field_apply_rows(int64_t count, const vector<float>& rows) {
    bool pb = concept_param_backed();
    const string bp = pb ? "fusion.param_field" : "fusion.concept_field";
    int64_t N = cfg.fusion.concept_field_units;
    int64_t K = cfg.fusion.concept_field_dim;
    int64_t rw = 3 * K + 24;
    if (N <= 0 || K <= 0 || count <= 0 || (int64_t)rows.size() < count * rw)
        return 0;
    if (!has(bp + ".write_cursor") || !has(bp + ".unit_valid")) return 0;
    if (!pb && !has(bp + ".word_keys")) return 0;
    torch::NoGradGuard ng;
    if (!pb) {
        concept_cache_active = -1;
        concept_cache_rows = Tensor();
        concept_lp_active = -1;
        concept_wk_lp = Tensor(); concept_dk_lp = Tensor(); concept_mk_lp = Tensor();
    }
    auto pot = torch::TensorOptions().dtype(torch::kFloat32);
    int64_t cursor = concept_field_cursor();
    cursor = std::max<int64_t>(0, std::min<int64_t>(cursor, N));
    if (pb) {
        if (!has(bp + ".active_rows"))
            throw std::runtime_error("param-backed concept field missing active_rows buffer");
        auto rows_view = concept_row_view();
        auto& valid_t = W.at(bp + ".unit_valid");
        auto& active_t = W.at(bp + ".active_rows");
        if ((int64_t)pf_occ.size() != N || (int64_t)pf_keys.size() != N * 3 * K ||
            pf_cached_cursor < 0) {
            pf_occ.assign((size_t)N, 0);
            pf_keys.assign((size_t)N * (size_t)(3 * K), 0.0f);
            if (cursor > 0) {
                auto act = active_t.narrow(0, 0, cursor)
                               .to(torch::kCPU, torch::kFloat32).contiguous();
                const float* ap = act.data_ptr<float>();
                auto idx_cpu = torch::from_blob((void*)ap, {cursor}, pot)
                                   .clone().to(torch::kLong);
                auto sel = rows_view.index_select(0, idx_cpu.to(dev))
                               .narrow(1, 0, 3 * K)
                               .to(torch::kCPU, torch::kFloat32).contiguous();
                const float* kp = sel.data_ptr<float>();
                for (int64_t i = 0; i < cursor; ++i) {
                    int64_t sl = (int64_t)std::llround(ap[i]);
                    if (sl >= 0 && sl < N) {
                        pf_occ[(size_t)sl] = 1;
                        std::memcpy(&pf_keys[(size_t)sl * 3 * K],
                                    kp + (size_t)i * 3 * K,
                                    (size_t)(3 * K) * sizeof(float));
                    }
                }
            }
            pf_cached_cursor = cursor;
        }
        int64_t processed = 0;
        for (int64_t i = 0; i < count && cursor < N; ++i) {
            const float* rp = rows.data() + (size_t)(i * rw);
            int64_t start = v74_concept_semantic_addr(rp, (int)K, N);
            int64_t slot = start;
            int64_t probes = 0;
            bool placed = false;
            while (probes < 65536) {
                if (!pf_occ[(size_t)slot]) {
                    Tensor newrow = torch::from_blob((void*)rp, {rw}, pot)
                                        .clone().to(dev);
                    rows_view.select(0, slot).copy_(newrow);
                    valid_t.select(0, slot).fill_(1.0f);
                    active_t.select(0, cursor).fill_((float)slot);
                    pf_occ[(size_t)slot] = 1;
                    std::memcpy(&pf_keys[(size_t)slot * 3 * K], rp,
                                (size_t)(3 * K) * sizeof(float));
                    ++cursor;
                    ++processed;
                    placed = true;
                    break;
                }
                // Only treat rows as duplicates when all three layer keys
                // (word prompt, definition response, meta line) nearly match.
                // Never overwrite the resident row's trained weights on a
                // duplicate; distinct prompts sharing boilerplate stay distinct.
                const float* op = &pf_keys[(size_t)slot * 3 * K];
                bool all_match = true;
                for (int layer = 0; layer < 3 && all_match; ++layer) {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    size_t off = (size_t)(layer * K);
                    for (int64_t k = 0; k < K; ++k) {
                        double a = (double)op[off + (size_t)k];
                        double b = (double)rp[off + (size_t)k];
                        dot += a * b; na += a * a; nb += b * b;
                    }
                    double sim = dot / (std::sqrt(na * nb) + 1e-12);
                    if (sim < 0.999) all_match = false;
                }
                if (all_match) {
                    ++processed;
                    placed = true;
                    break;
                }
                ++probes;
                slot = (start + probes) % N;
            }
            if (!placed) break;
        }
        W.at(bp + ".write_cursor").fill_((float)cursor);
        concept_cursor_cache = cursor;
        pf_cached_cursor = cursor;
        return processed;
    }
    int64_t cnt = std::min<int64_t>(count, N - cursor);
    if (cnt <= 0) return 0;
    vector<float> wk((size_t)cnt * K), dk((size_t)cnt * K), mk((size_t)cnt * K);
    vector<float> wv((size_t)cnt * 8), dv((size_t)cnt * 8), mv((size_t)cnt * 8);
    for (int64_t i = 0; i < cnt; ++i) {
        size_t base = (size_t)(i * rw);
        for (int k = 0; k < K; ++k) {
            wk[(size_t)i * K + (size_t)k] = rows[base + (size_t)k];
            dk[(size_t)i * K + (size_t)k] = rows[base + (size_t)K + (size_t)k];
            mk[(size_t)i * K + (size_t)k] = rows[base + (size_t)(2 * K) + (size_t)k];
        }
        for (int b = 0; b < 8; ++b) {
            wv[(size_t)i * 8 + (size_t)b] = rows[base + (size_t)(3 * K) + (size_t)b];
            dv[(size_t)i * 8 + (size_t)b] = rows[base + (size_t)(3 * K + 8) + (size_t)b];
            mv[(size_t)i * 8 + (size_t)b] = rows[base + (size_t)(3 * K + 16) + (size_t)b];
        }
    }
    auto make2 = [&](vector<float>& data, int64_t r, int64_t c) {
        return torch::from_blob(data.data(), {r, c}, pot).clone().to(dev);
    };
    W.at(bp + ".word_keys").narrow(0, cursor, cnt).copy_(make2(wk, cnt, K));
    W.at(bp + ".def_keys").narrow(0, cursor, cnt).copy_(make2(dk, cnt, K));
    W.at(bp + ".meta_keys").narrow(0, cursor, cnt).copy_(make2(mk, cnt, K));
    W.at(bp + ".word_values").narrow(0, cursor, cnt).copy_(make2(wv, cnt, 8));
    W.at(bp + ".def_values").narrow(0, cursor, cnt).copy_(make2(dv, cnt, 8));
    W.at(bp + ".meta_values").narrow(0, cursor, cnt).copy_(make2(mv, cnt, 8));
    W.at(bp + ".unit_valid").narrow(0, cursor, cnt).fill_(1.0f);
    W.at(bp + ".write_cursor").fill_((float)(cursor + cnt));
    concept_cursor_cache = cursor + cnt;
    return cnt;
}

int64_t V74Model::concept_field_ingest_multilevel(const string& text,
                                                   int64_t max_lines) {
    if (cfg.fusion.concept_field_units <= 0 ||
        cfg.fusion.concept_field_dim <= 0)
        return 0;
    auto lines = v74_extract_multilevel_concepts(text, max_lines);
    if (lines.empty()) return 0;
    int K = cfg.fusion.concept_field_dim;
    vector<float> rows;
    v74_encode_concept_rows(lines, 0, (int64_t)lines.size(), K, rows);
    return concept_field_apply_rows((int64_t)lines.size(), rows);
}

int64_t V74Model::concept_field_append(const vector<string>& lines, size_t& pos,
                                       int64_t max_n) {
    bool pb = concept_param_backed();
    const string bp = pb ? "fusion.param_field" : "fusion.concept_field";
    int64_t N = cfg.fusion.concept_field_units;
    int K = cfg.fusion.concept_field_dim;
    if (N <= 0 || K <= 0 || !has(bp + ".write_cursor") || !has(bp + ".unit_valid"))
        return 0;
    if (!pb && !has(bp + ".word_keys")) return 0;
    int64_t cursor = concept_field_cursor();
    cursor = std::max<int64_t>(0, std::min<int64_t>(cursor, N));
    int64_t avail = (int64_t)lines.size() - (int64_t)pos;
    int64_t cnt = std::min<int64_t>(max_n, std::min<int64_t>(avail, N - cursor));
    if (cnt <= 0) return 0;
    vector<float> rows;
    v74_encode_concept_rows(lines, pos, cnt, K, rows);
    int64_t applied = concept_field_apply_rows(cnt, rows);
    pos += (size_t)applied;
    return applied;
}

Tensor V74Model::concept_read(const Tensor& u) const {
    bool pb = concept_param_backed();
    const string bp = pb ? "fusion.param_field" : "fusion.concept_field";
    const string r = "fusion.deep_expand_concept";
    int B = u.size(0), T = u.size(1);
    auto zero = torch::zeros({B, T, 8}, u.options().dtype(torch::kFloat32));
    if (cfg.fusion.concept_field_units <= 0 ||
        !has(r + ".q_proj.weight") || !has(r + ".read_gate") ||
        !has(bp + ".unit_valid"))
        return zero;
    if (!pb && !has(bp + ".word_keys")) return zero;
    if (pb && !has(bp + ".active_rows")) return zero;
    auto gate = t(r + ".read_gate").to(torch::kFloat32);
    if (!training && gate_is_zero(r + ".read_gate", gate)) return zero;
    int64_t active = 0;
    Tensor valid;
    if (pb) {
        active = concept_field_cursor();
        active = std::max<int64_t>(0, std::min<int64_t>(active, cfg.fusion.concept_field_units));
    } else {
        valid = t(bp + ".unit_valid") > 0;
        active = (int64_t)valid.sum().item<int64_t>();
    }
    if (active <= 0) return zero;
    int64_t k_eff = std::min<int64_t>(32, active);
    int64_t K = cfg.fusion.concept_field_dim;
    Tensor wk, dk, mk, wv, dv, mv;
    bool rows_cached = false;
    if (pb) {
        auto view = concept_row_view();
        if (3 * K + 24 != view.size(1))
            throw std::runtime_error("concept field row width mismatch");
        Tensor rows_a;
        bool cache_rows = !training ||
                          !t("definition_lexicon.member_keys").requires_grad();
        rows_cached = cache_rows;
        if (cache_rows) {
            if (!concept_cache_rows.defined() || concept_cache_active <= 0 ||
                active < concept_cache_active) {
                auto idx = t(bp + ".active_rows").narrow(0, 0, active).to(torch::kLong);
                concept_cache_rows = view.index_select(0, idx).detach().contiguous();
                concept_cache_active = active;
                concept_cache_cap = active;
                concept_lp_active = -1;
                concept_lp_cap = 0;
                concept_wk_lp = Tensor(); concept_dk_lp = Tensor();
                concept_mk_lp = Tensor();
            } else if (active > concept_cache_active) {
                int64_t olda = concept_cache_active;
                int64_t rw = view.size(1);
                if (active > concept_cache_cap) {
                    int64_t ncap = std::min<int64_t>(
                        cfg.fusion.concept_field_units,
                        std::max<int64_t>(active, active + 16384));
                    auto nb = torch::empty({ncap, rw},
                                           concept_cache_rows.options());
                    nb.narrow(0, 0, olda).copy_(
                        concept_cache_rows.narrow(0, 0, olda));
                    concept_cache_rows = std::move(nb);
                    concept_cache_cap = ncap;
                }
                auto idx_new = t(bp + ".active_rows")
                                   .narrow(0, olda, active - olda)
                                   .to(torch::kLong);
                auto tmp = view.index_select(0, idx_new).detach();
                concept_cache_rows.narrow(0, olda, active - olda).copy_(tmp);
                concept_cache_active = active;
            }
            rows_a = concept_cache_rows.narrow(0, 0, active);
        } else {
            auto idx = t(bp + ".active_rows").narrow(0, 0, active).to(torch::kLong);
            rows_a = view.index_select(0, idx);
        }
        wk = rows_a.narrow(1, 0, K);
        dk = rows_a.narrow(1, K, K);
        mk = rows_a.narrow(1, 2 * K, K);
        wv = rows_a.narrow(1, 3 * K, 8);
        dv = rows_a.narrow(1, 3 * K + 8, 8);
        mv = rows_a.narrow(1, 3 * K + 16, 8);
    } else {
        wk = t(bp + ".word_keys").to(torch::kFloat32).narrow(0, 0, active);
        dk = t(bp + ".def_keys").to(torch::kFloat32).narrow(0, 0, active);
        mk = t(bp + ".meta_keys").to(torch::kFloat32).narrow(0, 0, active);
        wv = t(bp + ".word_values").to(torch::kFloat32).narrow(0, 0, active);
        dv = t(bp + ".def_values").to(torch::kFloat32).narrow(0, 0, active);
        mv = t(bp + ".meta_values").to(torch::kFloat32).narrow(0, 0, active);
        K = wk.size(1);
    }
    int64_t N = active;
    int64_t chunk = 128;
    bool pf_concept = std::getenv("V74_PROFILE_CONCEPT") != nullptr;
    auto pfc_clock = []() {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    auto pfc_sync = [](const Tensor& x) {
        if (x.defined() && x.numel() > 0)
            (void)x.flatten().slice(0, 0, 1).item<float>();
    };
    double pfc_prep = 0.0, pfc_mm = 0.0, pfc_bmax = 0.0, pfc_topb = 0.0;
    double pfc_gather = 0.0, pfc_topc = 0.0, pfc_post = 0.0;
    double pfc_cmm = 0.0, pfc_ctop = 0.0, pfc_cgather = 0.0, pfc_cbmm = 0.0;
    double pfc_delta = 0.0, pfc_build = 0.0, pfc_verify = 0.0;
    double pfc_ver_recall = 0.0;
    int64_t pfc_ver_n = 0;
    const char* cm_env = std::getenv("V74_CONCEPT_MODE");
    string cmode = cm_env ? string(cm_env) : string("cluster");
    int cblock = 256;
    if (const char* be = std::getenv("V74_CONCEPT_BLOCK")) {
        int bv = std::atoi(be);
        if (bv >= 8 && bv <= 1024) cblock = bv;
    }
    int cluster_K = 2048;
    if (const char* ke = std::getenv("V74_CONCEPT_K")) {
        int kv = std::atoi(ke);
        if (kv >= 64 && kv <= 32768) cluster_K = kv;
    }
    int cluster_C = 12;
    if (const char* ce = std::getenv("V74_CONCEPT_C")) {
        int cv = std::atoi(ce);
        if (cv >= 1 && cv <= 64) cluster_C = cv;
    }
    int cluster_iters = 4;
    if (const char* ie = std::getenv("V74_CONCEPT_ITERS")) {
        int iv = std::atoi(ie);
        if (iv >= 1 && iv <= 12) cluster_iters = iv;
    }
    int64_t cluster_delta_max = 8192;
    if (const char* de = std::getenv("V74_CONCEPT_DELTA")) {
        int64_t dv = std::atoll(de);
        if (dv >= 0 && dv <= 262144) cluster_delta_max = dv;
    }
    int cluster_topm = 8;
    if (const char* te = std::getenv("V74_CONCEPT_TOPM")) {
        int tv = std::atoi(te);
        if (tv >= 2 && tv <= 32) cluster_topm = tv;
    }
    double cluster_balance = 1.5;
    if (const char* bale = std::getenv("V74_CONCEPT_BALANCE")) {
        double bv = std::atof(bale);
        if (bv >= 1.0 && bv <= 8.0) cluster_balance = bv;
    }
    bool vf_concept = std::getenv("V74_CONCEPT_VERIFY") != nullptr;
    bool lowp = at::autocast::is_autocast_enabled(at::kCUDA);
    at::ScalarType lowdt = lowp ? at::autocast::get_autocast_dtype(at::kCUDA)
                                : at::kFloat;
    Tensor wk_lp, dk_lp, mk_lp;
    if (lowp) {
        double lp0 = pf_concept ? pfc_clock() : 0.0;
        if (rows_cached && pb && concept_lp_active == active &&
            concept_lp_dtype == lowdt && concept_wk_lp.defined() &&
            concept_dk_lp.defined() && concept_mk_lp.defined()) {
            wk_lp = concept_wk_lp.narrow(0, 0, active);
            dk_lp = concept_dk_lp.narrow(0, 0, active);
            mk_lp = concept_mk_lp.narrow(0, 0, active);
        } else {
            bool append_lp = rows_cached && pb &&
                concept_lp_dtype == lowdt &&
                concept_wk_lp.defined() && concept_dk_lp.defined() &&
                concept_mk_lp.defined() &&
                concept_lp_active > 0 && concept_lp_active < active;
            if (append_lp) {
                int64_t oldlp = concept_lp_active;
                if (active > concept_lp_cap) {
                    int64_t ncap = std::min<int64_t>(
                        cfg.fusion.concept_field_units,
                        std::max<int64_t>(active, active + 16384));
                    auto nwk = torch::empty({ncap, K}, concept_wk_lp.options());
                    auto ndk = torch::empty({ncap, K}, concept_dk_lp.options());
                    auto nmk = torch::empty({ncap, K}, concept_mk_lp.options());
                    nwk.narrow(0, 0, oldlp).copy_(
                        concept_wk_lp.narrow(0, 0, oldlp));
                    ndk.narrow(0, 0, oldlp).copy_(
                        concept_dk_lp.narrow(0, 0, oldlp));
                    nmk.narrow(0, 0, oldlp).copy_(
                        concept_mk_lp.narrow(0, 0, oldlp));
                    concept_wk_lp = std::move(nwk);
                    concept_dk_lp = std::move(ndk);
                    concept_mk_lp = std::move(nmk);
                    concept_lp_cap = ncap;
                }
                auto nw = wk.slice(0, oldlp, active).to(lowdt);
                auto nd = dk.slice(0, oldlp, active).to(lowdt);
                auto nm = mk.slice(0, oldlp, active).to(lowdt);
                concept_wk_lp.narrow(0, oldlp, active - oldlp).copy_(nw);
                concept_dk_lp.narrow(0, oldlp, active - oldlp).copy_(nd);
                concept_mk_lp.narrow(0, oldlp, active - oldlp).copy_(nm);
                concept_lp_active = active;
            } else {
                wk_lp = wk.to(lowdt);
                dk_lp = dk.to(lowdt);
                mk_lp = mk.to(lowdt);
                if (rows_cached && pb) {
                    concept_wk_lp = wk_lp;
                    concept_dk_lp = dk_lp;
                    concept_mk_lp = mk_lp;
                    concept_lp_active = active;
                    concept_lp_dtype = lowdt;
                    concept_lp_cap = active;
                }
            }
            if (rows_cached && pb) {
                wk_lp = concept_wk_lp.narrow(0, 0, active);
                dk_lp = concept_dk_lp.narrow(0, 0, active);
                mk_lp = concept_mk_lp.narrow(0, 0, active);
            }
        }
        chunk = 1024;
        if (pf_concept) {
            pfc_sync(wk_lp);
            pfc_prep += pfc_clock() - lp0;
        }
    }
    auto temps = torch::exp(t(r + ".log_temps").to(torch::kFloat32).clamp(-2.0f, 5.0f));
    auto mix = torch::softmax(t(r + ".layer_mix").to(torch::kFloat32), 0);
    Tensor valid1;
    if (!pb) valid1 = valid.narrow(0, 0, active).reshape({1, N});
    auto qall = l2norm(lin(u.to(torch::kFloat32), r + ".q_proj"), -1);
    auto qflat = qall.reshape({-1, K});
    int64_t M = qflat.size(0);
    bool keys_trainable = pb && t("definition_lexicon.member_keys").requires_grad();
    const char* cm_allow_env = std::getenv("V74_CONCEPT_MODE");
    bool cluster_requested = (cmode == "cluster") &&
        (approx_concept || cm_allow_env != nullptr);
    bool cluster_use = cluster_requested && pb && !keys_trainable &&
                       M >= 1024 && N >= 4096;
    const V74ConceptIndex* cidx_w = nullptr;
    const V74ConceptIndex* cidx_d = nullptr;
    const V74ConceptIndex* cidx_m = nullptr;
    if (cluster_use) {
        chunk = std::min<int64_t>(chunk, lowp ? 512 : 256);
        auto get_index = [&](const string& lname, const Tensor& kf,
                             const Tensor& kl) -> const V74ConceptIndex& {
            string key = "ci|" + lname + "|" + (lowp ? "lp" : "fp") + "|" +
                         std::to_string(cluster_K);
            auto it = concept_index_cache.find(key);
            bool rebuild = false;
            if (it == concept_index_cache.end()) {
                rebuild = true;
            } else {
                const auto& old = it->second;
                if (old.base_N <= 0 || old.base_N > N) rebuild = true;
                else if (N - old.base_N > cluster_delta_max) rebuild = true;
            }
            if (!rebuild) return it->second;
            double b0 = pf_concept ? pfc_clock() : 0.0;
            torch::NoGradGuard ng;
            int64_t Kc = std::min<int64_t>(cluster_K,
                                           std::max<int64_t>(64, N / 32));
            if (Kc > N) Kc = N;
            int64_t Kd = kf.size(1);
            auto kff = kf.to(torch::kFloat32).contiguous();
            auto kll = lowp ? kl.contiguous() : kff;
            auto opts_cpu_l = torch::TensorOptions().dtype(torch::kLong);
            auto opts_l = torch::TensorOptions().dtype(torch::kLong).device(dev);
            auto opts_f = kff.options();
            vector<int64_t> idxv((size_t)Kc);
            std::mt19937_64 irng(0x9e3779b97f4a7c15ULL ^
                                 (uint64_t)Kc ^ (uint64_t)N ^
                                 (uint64_t)Kd);
            for (int64_t i = 0; i < Kc; ++i)
                idxv[(size_t)i] = (int64_t)(irng() % (uint64_t)N);
            auto idx = torch::from_blob(idxv.data(), {Kc}, opts_cpu_l)
                           .clone().to(dev);
            auto cent = kff.index_select(0, idx).clone();
            for (int itn = 0; itn < cluster_iters; ++itn) {
                auto cent_l = lowp ? cent.to(lowdt) : cent;
                auto sum = torch::zeros({Kc, Kd}, opts_f);
                auto cnt = torch::zeros({Kc}, opts_f);
                for (int64_t st = 0; st < N; st += 4096) {
                    int64_t en = std::min<int64_t>(N, st + 4096);
                    auto sc = kll.slice(0, st, en).matmul(cent_l.t());
                    auto assign = sc.argmax(1);
                    auto ones = torch::ones({en - st}, opts_f);
                    cnt.scatter_add_(0, assign, ones);
                    sum.index_add_(0, assign, kff.slice(0, st, en));
                }
                cent = l2norm(sum / cnt.clamp_min(1.0f).unsqueeze(1), -1);
            }
            auto cent_l = lowp ? cent.to(lowdt) : cent;
            int64_t Mtop = std::min<int64_t>(cluster_topm, Kc);
            auto topids = torch::empty({N, Mtop}, opts_l);
            auto margins = torch::empty({N}, opts_f);
            for (int64_t st = 0; st < N; st += 4096) {
                int64_t en = std::min<int64_t>(N, st + 4096);
                auto sc = kll.slice(0, st, en).matmul(cent_l.t());
                auto tk = sc.topk(Mtop, -1, true, false);
                auto vals = std::get<0>(tk);
                auto ids = std::get<1>(tk);
                topids.slice(0, st, en).copy_(ids);
                if (Mtop >= 2) {
                    auto mg = vals.select(1, 0).to(torch::kFloat32) -
                              vals.select(1, 1).to(torch::kFloat32);
                    margins.slice(0, st, en).copy_(mg);
                } else {
                    margins.slice(0, st, en).fill_(0.0f);
                }
            }
            auto ids_cpu = topids.to(torch::kCPU, torch::kLong).contiguous();
            auto mar_cpu = margins.to(torch::kCPU, torch::kFloat32).contiguous();
            const int64_t* tp = ids_cpu.data_ptr<int64_t>();
            const float* mp = mar_cpu.data_ptr<float>();
            int64_t avg = (N + Kc - 1) / Kc;
            int64_t cap_limit = (int64_t)std::ceil(
                (double)N / (double)Kc * cluster_balance);
            cap_limit = std::max<int64_t>(avg, cap_limit);
            vector<int64_t> order((size_t)N);
            for (int64_t i = 0; i < N; ++i) order[(size_t)i] = i;
            std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
                float ma = mp[a], mb = mp[b];
                if (ma != mb) return ma > mb;
                return a < b;
            });
            vector<int64_t> counts_v((size_t)Kc, 0);
            vector<int64_t> assigned((size_t)N, 0);
            int64_t scan = 0;
            for (int64_t i : order) {
                int64_t chosen = -1;
                const int64_t* row = tp + (size_t)i * (size_t)Mtop;
                for (int64_t j = 0; j < Mtop; ++j) {
                    int64_t c = row[j];
                    if (c >= 0 && c < Kc && counts_v[(size_t)c] < cap_limit) {
                        chosen = c;
                        break;
                    }
                }
                if (chosen < 0) {
                    for (int64_t tries = 0; tries < Kc; ++tries) {
                        int64_t c = (scan + tries) % Kc;
                        if (counts_v[(size_t)c] < cap_limit) {
                            chosen = c;
                            scan = (c + 1) % Kc;
                            break;
                        }
                    }
                }
                if (chosen < 0) chosen = row[0];
                assigned[(size_t)i] = chosen;
                counts_v[(size_t)chosen]++;
            }
            vector<int64_t> remap((size_t)Kc, -1);
            vector<int64_t> old_ids;
            int64_t Kc2 = 0;
            for (int64_t c = 0; c < Kc; ++c) {
                if (counts_v[(size_t)c] > 0) {
                    remap[(size_t)c] = Kc2++;
                    old_ids.push_back(c);
                }
            }
            vector<int64_t> counts_new((size_t)Kc2, 0);
            int64_t maxc = 0;
            for (int64_t i = 0; i < N; ++i) {
                int64_t nc = remap[(size_t)assigned[(size_t)i]];
                counts_new[(size_t)nc]++;
                if (counts_new[(size_t)nc] > maxc) maxc = counts_new[(size_t)nc];
            }
            vector<int64_t> memv((size_t)Kc2 * (size_t)maxc, 0);
            vector<int64_t> pos((size_t)Kc2, 0);
            for (int64_t i = 0; i < N; ++i) {
                int64_t nc = remap[(size_t)assigned[(size_t)i]];
                memv[(size_t)nc * (size_t)maxc + (size_t)pos[(size_t)nc]++] = i;
            }
            auto old_t = torch::from_blob(old_ids.data(), {Kc2}, opts_cpu_l)
                             .clone().to(dev);
            V74ConceptIndex ci;
            auto cent_sel = cent.index_select(0, old_t);
            ci.cent = lowp ? cent_sel.to(lowdt).contiguous()
                           : cent_sel.contiguous();
            ci.members = torch::from_blob(
                             memv.data(), {Kc2, maxc}, opts_cpu_l)
                             .clone().to(dev);
            ci.counts = torch::from_blob(
                            counts_new.data(), {Kc2}, opts_cpu_l)
                            .clone().to(dev);
            ci.Kc = Kc2;
            ci.cap = maxc;
            ci.base_N = N;
            ci.max_count = maxc;
            auto ins = concept_index_cache.insert_or_assign(key, std::move(ci));
            if (pf_concept) {
                pfc_build += pfc_clock() - b0;
                std::cout << std::setprecision(4)
                          << "V74_CONCEPT_INDEX_BUILD layer=" << lname
                          << " N=" << N << " Kc=" << Kc2
                          << " cap=" << maxc << " limit=" << cap_limit
                          << " sec=" << (pfc_clock() - b0) << "\n"
                          << std::flush;
            }
            return ins.first->second;
        };
        cidx_w = &get_index("wk", wk, wk_lp);
        cidx_d = &get_index("dk", dk, dk_lp);
        cidx_m = &get_index("mk", mk, mk_lp);
    }
    vector<Tensor> outs;
    for (int64_t s = 0; s < M; s += chunk) {
        int64_t e = std::min<int64_t>(M, s + chunk);
        int64_t m = e - s;
        auto qc = qflat.slice(0, s, e);
        auto retrieve = [&](const Tensor& qv, const Tensor& keys,
                            const Tensor& keys_lp, const Tensor& qv_lp,
                            const V74ConceptIndex* cidx,
                            const Tensor& values, const Tensor& temp,
                            Tensor& ctx_key, Tensor& out_val) {
            Tensor topi;
            bool cluster_this = cidx && cluster_use &&
                                (cluster_C * cidx->cap >= k_eff) &&
                                (cidx->base_N <= N);
            {
                torch::NoGradGuard ng;
                double p0 = pf_concept ? pfc_clock() : 0.0;
                auto exact_select = [&](const Tensor& sc_in) -> Tensor {
                    Tensor sc = sc_in;
                    if (valid1.defined())
                        sc = torch::where(valid1.expand({m, N}), sc,
                                          torch::full_like(sc, -30000.0f));
                    if (cmode == "direct" || N < 4096) {
                        return std::get<1>(sc.topk(k_eff, -1, true, false));
                    }
                    const int64_t B = cblock;
                    Tensor bmax;
                    if (cmode == "pool") {
                        auto sp = sc.unsqueeze(1);
                        int64_t kb[1] = {B}, sb[1] = {B};
                        int64_t zb[1] = {0}, ob[1] = {1};
                        auto pl = at::max_pool1d(
                            sp, at::IntArrayRef(kb, 1), at::IntArrayRef(sb, 1),
                            at::IntArrayRef(zb, 1), at::IntArrayRef(ob, 1), true);
                        bmax = pl.squeeze(1);
                    } else {
                        int64_t Nfull = N / B;
                        int64_t rem = N % B;
                        auto full = sc.slice(1, 0, Nfull * B)
                                        .reshape({m, Nfull, B});
                        bmax = std::get<0>(full.max(-1));
                        if (rem > 0) {
                            auto tm = std::get<0>(
                                sc.slice(1, Nfull * B, N).max(-1, true));
                            bmax = torch::cat({bmax, tm}, 1);
                        }
                    }
                    if (pf_concept) { pfc_sync(bmax); pfc_bmax += pfc_clock() - p0; p0 = pfc_clock(); }
                    auto topb = std::get<1>(
                        bmax.topk(k_eff, -1, true, false));
                    if (pf_concept) { pfc_sync(topb); pfc_topb += pfc_clock() - p0; p0 = pfc_clock(); }
                    auto offs = torch::arange(
                                    B, sc.options().dtype(torch::kLong))
                                    .reshape({1, 1, B});
                    auto cand = (topb.unsqueeze(-1) * B + offs)
                                    .reshape({m, k_eff * B});
                    auto cand_c = cand.clamp_max(N - 1);
                    auto cscore = sc.gather(1, cand_c);
                    if (pf_concept) { pfc_sync(cscore); pfc_gather += pfc_clock() - p0; p0 = pfc_clock(); }
                    if (N % B != 0) {
                        auto ok = cand < N;
                        cscore = torch::where(
                            ok, cscore,
                            torch::full_like(cscore, -30000.0f));
                    }
                    auto t2 = cscore.topk(k_eff, -1, true, false);
                    auto i2 = std::get<1>(t2);
                    if (pf_concept) { pfc_sync(i2); pfc_topc += pfc_clock() - p0; p0 = pfc_clock(); }
                    return cand_c.gather(1, i2);
                };
                if (cluster_this) {
                    auto opts_l = torch::TensorOptions().dtype(torch::kLong).device(dev);
                    auto qdet = lowp ? qv_lp.detach() : qv.detach();
                    auto cs = qdet.matmul(cidx->cent.t());
                    int64_t C = std::min<int64_t>(cluster_C, cidx->Kc);
                    auto topc = std::get<1>(cs.topk(C, -1, true, false));
                    if (pf_concept) { pfc_sync(topc); pfc_cmm += pfc_clock() - p0; p0 = pfc_clock(); }
                    int64_t cp = cidx->cap;
                    auto mem = cidx->members.index_select(0, topc.reshape({-1}))
                                   .reshape({m, C, cp});
                    auto cnt = cidx->counts.index_select(0, topc.reshape({-1}))
                                   .reshape({m, C, 1});
                    if (pf_concept) { pfc_sync(mem); pfc_ctop += pfc_clock() - p0; p0 = pfc_clock(); }
                    auto ar = torch::arange(cp, opts_l).reshape({1, 1, cp});
                    auto vmask = ar < cnt;
                    auto cand = mem.reshape({m, C * cp});
                    auto vflat = vmask.reshape({m, C * cp});
                    auto keys_c = (lowp ? keys_lp : keys)
                                      .index_select(0, cand.reshape({-1}))
                                      .reshape({m, C * cp, K});
                    if (pf_concept) { pfc_sync(keys_c); pfc_cgather += pfc_clock() - p0; p0 = pfc_clock(); }
                    auto sc_c = torch::bmm(qdet.unsqueeze(1),
                                           keys_c.transpose(1, 2)).squeeze(1);
                    if (pf_concept) { pfc_sync(sc_c); pfc_cbmm += pfc_clock() - p0; p0 = pfc_clock(); }
                    int64_t base = cidx->base_N;
                    int64_t delta = N - base;
                    Tensor sc_all = sc_c;
                    Tensor cand_all = cand;
                    Tensor valid_all = vflat;
                    if (delta > 0) {
                        auto dk_src = (lowp ? keys_lp : keys).slice(0, base, N);
                        auto sc_d = qdet.matmul(dk_src.t());
                        auto d_idx = torch::arange(base, N, opts_l)
                                         .reshape({1, delta}).expand({m, delta});
                        auto d_val = torch::ones(
                            {m, delta},
                            torch::TensorOptions().dtype(torch::kBool).device(dev));
                        sc_all = torch::cat({sc_c, sc_d}, 1);
                        cand_all = torch::cat({cand, d_idx}, 1);
                        valid_all = torch::cat({vflat, d_val}, 1);
                        if (pf_concept) { pfc_sync(sc_d); pfc_delta += pfc_clock() - p0; p0 = pfc_clock(); }
                    }
                    sc_all = torch::where(valid_all, sc_all,
                                          torch::full_like(sc_all, -30000.0f));
                    auto tc = sc_all.topk(k_eff, -1, true, false);
                    topi = cand_all.gather(1, std::get<1>(tc));
                    if (pf_concept) { pfc_sync(topi); pfc_ctop += pfc_clock() - p0; p0 = pfc_clock(); }
                    if (vf_concept) {
                        auto sc_full = lowp
                            ? qv_lp.detach().matmul(keys_lp.t())
                            : qv.detach().matmul(keys.t());
                        auto topi_exact = exact_select(sc_full);
                        auto hit = topi.unsqueeze(2).eq(topi_exact.unsqueeze(1))
                                       .any(2).to(torch::kFloat32).sum(1);
                        double ov = hit.mean().item<double>();
                        pfc_ver_recall += ov * (double)m;
                        pfc_ver_n += m;
                    }
                } else {
                    auto sc = lowp
                        ? qv_lp.detach().matmul(keys_lp.t())
                        : qv.detach().matmul(keys.t());
                    if (pf_concept) { pfc_sync(sc); pfc_mm += pfc_clock() - p0; p0 = pfc_clock(); }
                    topi = exact_select(sc);
                }
            }
            double ps0 = pf_concept ? pfc_clock() : 0.0;
            if (pf_concept) pfc_sync(topi);
            auto flat = topi.reshape({-1});
            auto ksel = keys.index_select(0, flat).reshape({m, k_eff, K});
            auto ssel = (ksel * qv.unsqueeze(1)).sum(-1) * temp;
            auto w = torch::softmax(ssel.to(torch::kFloat32), -1);
            ctx_key = (w.unsqueeze(-1) * ksel).sum(1);
            auto vsel = values.index_select(0, flat)
                            .reshape({m, k_eff, 8}).to(torch::kFloat32);
            out_val = (w.unsqueeze(-1) * vsel).sum(1);
            if (pf_concept) {
                pfc_sync(out_val);
                pfc_post += pfc_clock() - ps0;
            }
        };
        auto qc_lp = lowp ? qc.to(lowdt) : qc;
        Tensor cw, ow;
        retrieve(qc, wk, wk_lp, qc_lp, cidx_w, wv, temps.select(0, 0), cw, ow);
        auto qd = l2norm(qc + lin(cw.to(qc.dtype()), r + ".wd"), -1);
        auto qd_lp = lowp ? qd.to(lowdt) : qd;
        Tensor cdk, od;
        retrieve(qd, dk, dk_lp, qd_lp, cidx_d, dv, temps.select(0, 1), cdk, od);
        auto qm = l2norm(qd + lin(cdk.to(qd.dtype()), r + ".dm"), -1);
        auto qm_lp = lowp ? qm.to(lowdt) : qm;
        Tensor cm, om;
        retrieve(qm, mk, mk_lp, qm_lp, cidx_m, mv, temps.select(0, 2), cm, om);
        auto res = mix.select(0, 0) * ow + mix.select(0, 1) * od +
                   mix.select(0, 2) * om;
        res = res * gate.reshape({1, 8});
        if (has(r + ".unk_collapse"))
            res = res + t(r + ".unk_collapse").to(torch::kFloat32).reshape({1, 8});
        outs.push_back(res);
    }
    if (outs.empty()) return zero;
    if (pf_concept) {
        std::cout << std::setprecision(4)
                  << "V74_CONCEPT_PROFILE N=" << N << " M=" << M
                  << " mode=" << cmode << " chunk=" << chunk
                  << " prep=" << pfc_prep << " mm=" << pfc_mm
                  << " bmax=" << pfc_bmax << " topb=" << pfc_topb
                  << " gather=" << pfc_gather << " topc=" << pfc_topc
                  << " post=" << pfc_post
                  << " build=" << pfc_build
                  << " cmm=" << pfc_cmm << " ctop=" << pfc_ctop
                  << " cgather=" << pfc_cgather << " cbmm=" << pfc_cbmm
                  << " delta=" << pfc_delta;
        if (pfc_ver_n > 0)
            std::cout << " recall=" << (pfc_ver_recall / (double)pfc_ver_n)
                      << " vern=" << pfc_ver_n;
        std::cout << "\n" << std::flush;
    }
    return torch::cat(outs, 0).reshape({B, T, 8}).to(u.dtype());
}
vector<Tensor> V74Model::byte_hex_features(const Tensor& input_bits,
                                           const Tensor& prefix, int bit) const {
    auto ib = input_bits.to(torch::kFloat32);
    auto pf = prefix.to(torch::kFloat32);
    int64_t B = ib.size(0), T = ib.size(1);
    auto opts = ib.options();
    auto& w = cached_tensor("bits_pow2_f32", [&]() {
        return torch::tensor({128.0f, 64.0f, 32.0f, 16.0f, 8.0f,
                              4.0f, 2.0f, 1.0f}, opts);
    });
    auto ar = torch::arange(16, opts.dtype(torch::kLong));
    auto prev_val = (ib * w).sum(-1);
    auto hi = torch::floor(prev_val / 16.0f);
    auto lo = prev_val - 16.0f * hi;
    auto hi_oh = (hi.to(torch::kLong).unsqueeze(-1) == ar).to(torch::kFloat32);
    auto lo_oh = (lo.to(torch::kLong).unsqueeze(-1) == ar).to(torch::kFloat32);
    auto f1 = [&](const Tensor& x) { return x.to(torch::kFloat32).unsqueeze(-1); };
    auto sp = f1((prev_val == 9.0f) | (prev_val == 10.0f) |
                 (prev_val == 13.0f) | (prev_val == 32.0f));
    auto dig = f1((prev_val >= 48.0f) & (prev_val <= 57.0f));
    auto up = f1((prev_val >= 65.0f) & (prev_val <= 90.0f));
    auto low = f1((prev_val >= 97.0f) & (prev_val <= 122.0f));
    auto punct = f1(((prev_val >= 33.0f) & (prev_val <= 47.0f)) |
                    ((prev_val >= 58.0f) & (prev_val <= 64.0f)) |
                    ((prev_val >= 91.0f) & (prev_val <= 96.0f)) |
                    ((prev_val >= 123.0f) & (prev_val <= 126.0f)));
    auto ctrl = f1((prev_val < 32.0f) | (prev_val == 127.0f));
    auto bit_sum = ib.sum(-1);
    auto popc = f1(bit_sum / 8.0f);
    auto parity = f1(bit_sum - 2.0f * torch::floor(bit_sum / 2.0f));
    auto hi_pop = f1(ib.slice(-1, 0, 4).sum(-1) / 4.0f);
    auto lo_pop = f1(ib.slice(-1, 4, 8).sum(-1) / 4.0f);
    auto trans = f1((ib.slice(-1, 1, 8) - ib.slice(-1, 0, 7)).abs().sum(-1) / 7.0f);
    auto pval = (pf * w).sum(-1);
    auto phi = torch::floor(pval / 16.0f);
    auto plo = pval - 16.0f * phi;
    auto phi_oh = (phi.to(torch::kLong).unsqueeze(-1) == ar).to(torch::kFloat32);
    auto plo_oh = (plo.to(torch::kLong).unsqueeze(-1) == ar).to(torch::kFloat32);
    auto p_norm = f1(pval / 255.0f);
    auto p_pop = f1(pf.sum(-1) / 8.0f);
    auto pos = torch::arange(8, opts.dtype(torch::kLong)).reshape({1, 1, 8});
    auto bit_oh = (pos == (int64_t)bit).to(torch::kFloat32).expand({B, T, 8});
    auto mf = [&](const Tensor& cond) {
        return cond.to(torch::kFloat32).unsqueeze(-1);
    };
    auto u_ascii = mf(prev_val < 128.0f);
    auto u_cont = mf((prev_val >= 128.0f) & (prev_val <= 191.0f));
    auto u_lead2_c = ((prev_val >= 194.0f) & (prev_val <= 223.0f));
    auto u_lead3_c = ((prev_val >= 224.0f) & (prev_val <= 239.0f));
    auto u_lead4_c = ((prev_val >= 240.0f) & (prev_val <= 244.0f));
    auto u_lead2 = mf(u_lead2_c);
    auto u_lead3 = mf(u_lead3_c);
    auto u_lead4 = mf(u_lead4_c);
    auto u_invalid = mf(((prev_val >= 192.0f) & (prev_val <= 193.0f)) |
                        (prev_val >= 245.0f));
    auto u_exp = f1((u_lead2_c.to(torch::kFloat32) +
                     2.0f * u_lead3_c.to(torch::kFloat32) +
                     3.0f * u_lead4_c.to(torch::kFloat32)) / 3.0f);
    auto u_nonascii = mf(prev_val >= 128.0f);
    auto u_nul = mf(prev_val == 0.0f);
    auto u_bom = mf((prev_val == 239.0f) | (prev_val == 254.0f) |
                    (prev_val == 255.0f));
    auto u_c1 = mf((prev_val >= 128.0f) & (prev_val <= 159.0f));
    auto u_cjk = mf((prev_val >= 227.0f) & (prev_val <= 237.0f));
    auto u_emoji = mf((prev_val >= 240.0f) & (prev_val <= 244.0f));
    auto u_latin = mf((prev_val >= 194.0f) & (prev_val <= 203.0f));
    auto u_comb = mf((prev_val >= 204.0f) & (prev_val <= 205.0f));
    auto u_semitic = mf((prev_val >= 216.0f) & (prev_val <= 219.0f));
    auto u_indic = mf(prev_val == 224.0f);
    auto u_symbol = mf(prev_val == 226.0f);
    auto u_hex = mf(((prev_val >= 48.0f) & (prev_val <= 57.0f)) |
                    ((prev_val >= 65.0f) & (prev_val <= 70.0f)) |
                    ((prev_val >= 97.0f) & (prev_val <= 102.0f)));
    auto u_ws = mf((prev_val == 9.0f) | (prev_val == 10.0f) |
                   (prev_val == 13.0f) | (prev_val == 32.0f));
    auto u_quote = mf((prev_val == 34.0f) | (prev_val == 39.0f) |
                      (prev_val == 96.0f));
    auto u_print = mf((prev_val >= 32.0f) & (prev_val <= 126.0f));
    auto u_nibeq = mf(hi == lo);
    auto u_struct = mf(u_lead2_c | u_lead3_c | u_lead4_c |
                       ((prev_val >= 128.0f) & (prev_val <= 191.0f)));
    auto bit_f = torch::cat({ib, pf, popc, parity, hi_pop, lo_pop, trans, bit_oh}, -1);
    auto hex_f = torch::cat({hi_oh, lo_oh, phi_oh, plo_oh}, -1);
    auto byte_f = torch::cat({f1(prev_val / 255.0f), sp, dig, up, low,
                              punct, ctrl, p_norm, p_pop,
                              u_ascii, u_cont, u_lead2, u_lead3, u_lead4,
                              u_invalid, u_exp, u_nonascii, u_nul, u_bom,
                              u_c1, u_cjk, u_emoji, u_latin, u_comb,
                              u_semitic, u_indic, u_symbol, u_hex, u_ws,
                              u_quote, u_print, u_nibeq, u_struct}, -1);
    if (bit_f.size(-1) != V74_BIT_FEAT_DIM ||
        hex_f.size(-1) != V74_HEX_FEAT_DIM ||
        byte_f.size(-1) != V74_BYTE_FEAT_DIM)
        throw std::runtime_error("internal tri-branch feature width mismatch");
    return {bit_f, hex_f, byte_f};
}

vector<uint8_t> V74Model::generate_bytes(const vector<uint8_t>& prompt,
                                         const V74GenOpts& gopt) const {
    if (prompt.empty()) throw std::runtime_error("v74-generate requires a non-empty prompt");
    if (cfg.lb.dim > 0 && cfg.lb.mode != "logits")
        throw std::runtime_error("v74-generate: only logits-mode long branch is supported");
    int L = (int)prompt.size();
    vector<float> pv((size_t)L * 8);
    for (int i = 0; i < L; ++i)
        for (int k = 0; k < 8; ++k) pv[(size_t)i * 8 + k] = BIT_VAL[prompt[(size_t)i]][k];
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto bits = torch::from_blob(pv.data(), {1, L, 8},
                                 torch::TensorOptions().dtype(torch::kFloat32))
                    .clone().to(dev);
    std::mt19937_64 rng(gopt.seed);
    std::uniform_real_distribution<double> urd(0.0, 1.0);
    vector<uint8_t> out = prompt;
    float temp = std::max(gopt.temperature, 1e-5f);
    bool profile_gen = std::getenv("V74_PROFILE_GEN") != nullptr;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    double prof_enc = 0, prof_super = 0, prof_readprep = 0, prof_readeval = 0;
    double prof_bits = 0, prof_loop = 0;
    int prof_steps = 0;
    V74Utf8State u8state;
    if (gopt.utf8_clean) {
        for (uint8_t b : prompt) {
            V74Utf8State nx;
            if (v74_utf8_step(u8state, b, nx)) u8state = nx;
            else u8state = V74Utf8State();
        }
    }
    // All 255 internal bit-tree nodes: rows ordered by depth b then prefix p.
    vector<float> allprefv((size_t)255 * 8, 0.0f);
    {
        int row = 0;
        for (int b = 0; b < 8; ++b) {
            int K = 1 << b;
            for (int p = 0; p < K; ++p) {
                for (int j = 0; j < b; ++j)
                    allprefv[(size_t)row * 8 + (size_t)j] =
                        (float)((p >> (b - 1 - j)) & 1);
                ++row;
            }
        }
    }
    auto all_pref = torch::from_blob(allprefv.data(), {255, 1, 8},
                                     torch::TensorOptions().dtype(torch::kFloat32))
                        .clone().to(dev);
    bool thought_on = cfg.fusion.deep_expand_thought_dim > 0 &&
                      has("fusion.deep_expand_thought.in_proj.weight");
    Tensor thought_state, thought_seq_full, u_full_prompt;
    Tensor icl_k_cache, icl_v_cache;
    bool parse_enabled = cfg.fusion.deep_expand_multilevel_parse != 0 &&
                         has("definition_lexicon.member_keys");
    bool inc_gen = incremental_generate;
    V74IncrementalCache inc_cache;
    Tensor inc_hc_last, inc_hn_last, inc_hb_last, inc_branch_last, inc_parse_last;
    if (inc_gen) {
        vector<Tensor> hc_parts, hn_parts, hb_parts, branch_parts, parse_parts;
        hc_parts.reserve(L);
        hn_parts.reserve(L);
        hb_parts.reserve(L);
        branch_parts.reserve(L);
        parse_parts.reserve(L);
        for (int i = 0; i < L; ++i) {
            auto tok = bits.slice(1, i, i + 1);
            auto hci = bit_core_step(tok, inc_cache);
            hc_parts.push_back(hci);
            inc_hc_last = hci;
            if (cfg.lb.dim > 0) {
                auto bhi = long_branch_step(tok, inc_cache);
                branch_parts.push_back(bhi);
                inc_branch_last = bhi;
            }
            auto hni = nt_step(tok, inc_cache);
            auto hbi = bt_step(tok, inc_cache);
            hn_parts.push_back(hni);
            hb_parts.push_back(hbi);
            inc_hn_last = hni;
            inc_hb_last = hbi;
            if (parse_enabled) {
                auto pi = parse_step(tok, inc_cache);
                if (pi.defined()) {
                    parse_parts.push_back(pi);
                    inc_parse_last = pi;
                }
            }
        }
        auto hc_full = torch::cat(hc_parts, 1);
        auto hn_full = torch::cat(hn_parts, 1);
        auto hb_full = torch::cat(hb_parts, 1);
        Tensor bh_full;
        if (!branch_parts.empty()) bh_full = torch::cat(branch_parts, 1);
        auto base_u = lin_nb(hc_full, "fusion.core_proj") +
                      lin_nb(hn_full, "fusion.nt_proj") +
                      lin_nb(hb_full, "fusion.bt_proj");
        if (has("fusion.long_proj.weight") && bh_full.defined())
            base_u = base_u +
                     lin_nb(bh_full.to(base_u.dtype()), "fusion.long_proj");
        if (thought_on) {
            auto u_full = base_u;
            if (cfg.fusion.deep_expand_icl_bridge != 0) {
                icl_prepare_kv(base_u, icl_k_cache, icl_v_cache);
                auto icl0 = icl_forward(base_u, bits);
                if (icl0.defined()) u_full = u_full + icl0.to(u_full.dtype());
            }
            if (parse_enabled && !parse_parts.empty()) {
                auto p0 = torch::cat(parse_parts, 1);
                if (p0.defined()) u_full = u_full + p0.to(u_full.dtype());
            }
            u_full_prompt = u_full;
            thought_seq_full = thought_forward_seq(u_full);
            thought_state = thought_seq_full.slice(1, L - 1, L);
        }
    } else if (thought_on) {
        auto hc_full = bit_core_encode(bits);
        Tensor bh_full;
        if (cfg.lb.dim > 0) {
            auto dummy_tgt = torch::zeros({1, L, 8}, opts);
            auto lbr = long_branch_forward(bits, dummy_tgt, Tensor(), Tensor());
            bh_full = lbr.second;
        }
        auto hn_full = nt_forward(bits);
        auto hb_full = bt_forward(bits);
        auto u_full = lin_nb(hc_full, "fusion.core_proj") +
                      lin_nb(hn_full, "fusion.nt_proj") +
                      lin_nb(hb_full, "fusion.bt_proj");
        if (has("fusion.long_proj.weight") && bh_full.defined())
            u_full = u_full + lin_nb(bh_full.to(u_full.dtype()), "fusion.long_proj");
        if (cfg.fusion.deep_expand_icl_bridge != 0) {
            icl_prepare_kv(u_full, icl_k_cache, icl_v_cache);
            auto icl0 = icl_forward(u_full, bits);
            if (icl0.defined()) u_full = u_full + icl0.to(u_full.dtype());
        }
        if (cfg.fusion.deep_expand_multilevel_parse != 0) {
            auto p0 = parse_forward(bits);
            if (p0.defined()) u_full = u_full + p0.to(u_full.dtype());
        }
        u_full_prompt = u_full;
        thought_seq_full = thought_forward_seq(u_full);
        thought_state = thought_seq_full.slice(1, L - 1, L);
    }
    bool monitor_on = has("fusion.monitor.in.weight") &&
                      has("fusion.superpos.read_conf.weight");
    Tensor monitor_state, reason_prev, meta_state;
    if (monitor_on && cfg.fusion.deep_expand_superpos_dim > 0 &&
        has("fusion.superpos.word_chain_table") &&
        thought_seq_full.defined()) {
        Tensor ta_full = has("fusion.deep_expand_thought.aux_head.weight")
                             ? lin(thought_seq_full, "fusion.deep_expand_thought.aux_head")
                             : torch::zeros({1, L, V74_THOUGHT_AUX_DIM}, opts);
        SuperposOut sp_prompt = superpos_forward(u_full_prompt, thought_seq_full,
                                                 ta_full, bits, nullptr, nullptr,
                                                 &monitor_state, true,
                                                 nullptr, &meta_state);
        if (sp_prompt.reason.defined())
            reason_prev = sp_prompt.reason.slice(1, L - 1, L).reshape({1, 1, 32});
    }
    if (!reason_prev.defined())
        reason_prev = torch::zeros({1, 1, 32}, opts);
    for (int step = 0; step < gopt.max_new_bytes; ++step) {
        double loop_t0 = profile_gen ? now_ms() : 0.0;
        double enc_t0 = profile_gen ? now_ms() : 0.0;
        int64_t T = bits.size(1);
        Tensor hc, branch_h, hn, hb;
        Tensor parse_last;
        if (inc_gen) {
            if (step == 0) {
                hc = inc_hc_last;
                if (cfg.lb.dim > 0) branch_h = inc_branch_last;
                hn = inc_hn_last;
                hb = inc_hb_last;
                if (parse_enabled) parse_last = inc_parse_last;
            } else {
                auto new_tok = bits.slice(1, T - 1, T);
                hc = bit_core_step(new_tok, inc_cache);
                if (cfg.lb.dim > 0)
                    branch_h = long_branch_step(new_tok, inc_cache);
                hn = nt_step(new_tok, inc_cache);
                hb = bt_step(new_tok, inc_cache);
                if (parse_enabled) {
                    auto p = parse_step(new_tok, inc_cache);
                    if (p.defined()) parse_last = p;
                }
            }
        } else {
            auto hc_full = bit_core_encode(bits);
            hc = hc_full.slice(1, T - 1, T);
            Tensor branch_h_full;
            if (cfg.lb.dim > 0) {
                auto dummy_tgt = torch::zeros({1, T, 8}, opts);
                auto lbr = long_branch_forward(bits, dummy_tgt, Tensor(), Tensor());
                branch_h_full = lbr.second;
                branch_h = branch_h_full.slice(1, T - 1, T);
            }
            auto hn_full = nt_forward(bits);
            auto hb_full = bt_forward(bits);
            hn = hn_full.slice(1, T - 1, T);
            hb = hb_full.slice(1, T - 1, T);
        }
        auto pc = lin_nb(hc, "fusion.core_proj");
        auto pn = lin_nb(hn, "fusion.nt_proj");
        auto pb = lin_nb(hb, "fusion.bt_proj");
        auto last_bits = bits.slice(1, T - 1, T);
        auto u_last = pc + pn + pb;
        if (has("fusion.long_proj.weight") && branch_h.defined())
            u_last = u_last + lin_nb(branch_h.to(u_last.dtype()), "fusion.long_proj");
        Tensor icl_last;
        if (cfg.fusion.deep_expand_icl_bridge != 0 && icl_k_cache.defined()) {
            icl_last = icl_cached_last(u_last, bits, icl_k_cache,
                                       icl_v_cache, step > 0);
            u_last = u_last + icl_last.to(u_last.dtype());
        }
        if (parse_enabled) {
            if (!inc_gen) {
                auto pfull = parse_forward(bits);
                if (pfull.defined())
                    parse_last = pfull.slice(1, T - 1, T);
            }
            if (parse_last.defined())
                u_last = u_last + parse_last.to(u_last.dtype());
        }
        if (profile_gen) {
            prof_enc += now_ms() - enc_t0;
            enc_t0 = now_ms();
        }
        if (thought_on && step > 0)
            thought_state = thought_step(u_last, thought_state);
        SuperposOut sp_t;
        Tensor concept_pre_t;
        bool have_sp_t = false, have_concept_t = false;
        Tensor ts_t = thought_state;
        bool concept_on =
            cfg.fusion.concept_field_units > 0 &&
            (has("fusion.concept_field.word_keys") ||
             (concept_param_backed() && has("fusion.param_field.unit_valid") &&
              has("fusion.param_field.active_rows") &&
              has("definition_lexicon.member_keys"))) &&
            has("fusion.deep_expand_concept.q_proj.weight");
        float xs_gen = inference_expand_scale;
        if (cfg.fusion.deep_expand_superpos_dim > 0 &&
            has("fusion.superpos.word_chain_table")) {
            if (!ts_t.defined())
                ts_t = torch::zeros({1, 1, cfg.fusion.deep_expand_thought_dim}, opts);
            if (ts_t.dim() == 2) ts_t = ts_t.unsqueeze(1);
            Tensor ta_t = has("fusion.deep_expand_thought.aux_head.weight")
                              ? lin(ts_t, "fusion.deep_expand_thought.aux_head")
                              : torch::zeros({1, 1, V74_THOUGHT_AUX_DIM}, opts);
            auto apply_prev = [&](SuperposOut& s) {
                if (monitor_on && reason_prev.defined())
                    s = superpos_feedback(s, reason_prev);
            };
            bool two_pass = cfg.fusion.deep_expand_superpos_loop != 0 &&
                            concept_on &&
                            has("fusion.deep_expand_thought.hier_proj.weight");
            Tensor new_mon, new_meta;
            sp_t = superpos_forward(u_last, ts_t, ta_t, last_bits, nullptr,
                                    two_pass ? nullptr : (monitor_on ? &monitor_state : nullptr),
                                    two_pass ? nullptr : (monitor_on ? &new_mon : nullptr),
                                    !two_pass,
                                    two_pass ? nullptr : (monitor_on ? &meta_state : nullptr),
                                    two_pass ? nullptr : (monitor_on ? &new_meta : nullptr));
            have_sp_t = sp_t.bit_logits.defined();
            if (!two_pass && monitor_on && new_mon.defined())
                monitor_state = new_mon;
            if (!two_pass && monitor_on && new_meta.defined())
                meta_state = new_meta;
            if (have_sp_t) apply_prev(sp_t);
            if (have_sp_t && two_pass) {
                auto state_hier1 = lin(ts_t, "fusion.deep_expand_thought.hier_proj");
                if (xs_gen != 1.0f) state_hier1 = state_hier1 * xs_gen;
                auto hq1 = u_last + state_hier1;
                if (sp_t.hier.defined()) hq1 = hq1 + sp_t.hier * xs_gen;
                Tensor c1 = concept_read(hq1);
                if (c1.defined()) {
                    concept_pre_t = c1;
                    have_concept_t = true;
                    Tensor ci = (xs_gen != 1.0f) ? (c1 * xs_gen) : c1;
                    Tensor new_mon2, new_meta2;
                    sp_t = superpos_forward(u_last, ts_t, ta_t, last_bits, &ci,
                                            monitor_on ? &monitor_state : nullptr,
                                            monitor_on ? &new_mon2 : nullptr, true,
                                            monitor_on ? &meta_state : nullptr,
                                            monitor_on ? &new_meta2 : nullptr);
                    have_sp_t = sp_t.bit_logits.defined();
                    if (monitor_on && new_mon2.defined()) monitor_state = new_mon2;
                    if (monitor_on && new_meta2.defined()) meta_state = new_meta2;
                } else {
                    Tensor new_mon2, new_meta2;
                    sp_t = superpos_forward(u_last, ts_t, ta_t, last_bits, nullptr,
                                            monitor_on ? &monitor_state : nullptr,
                                            monitor_on ? &new_mon2 : nullptr, true,
                                            monitor_on ? &meta_state : nullptr,
                                            monitor_on ? &new_meta2 : nullptr);
                    have_sp_t = sp_t.bit_logits.defined();
                    if (monitor_on && new_mon2.defined()) monitor_state = new_mon2;
                    if (monitor_on && new_meta2.defined()) meta_state = new_meta2;
                }
                if (have_sp_t) apply_prev(sp_t);
            }
            if (have_sp_t && sp_t.reason.defined())
                reason_prev = sp_t.reason.reshape({1, 1, 32});
        }
        if (concept_on && ts_t.defined() && !have_concept_t &&
            has("fusion.deep_expand_thought.hier_proj.weight")) {
            auto state_hier_t = lin(ts_t, "fusion.deep_expand_thought.hier_proj");
            if (xs_gen != 1.0f) state_hier_t = state_hier_t * xs_gen;
            auto hq = u_last + state_hier_t;
            if (have_sp_t && sp_t.hier.defined())
                hq = hq + sp_t.hier * xs_gen;
            concept_pre_t = concept_read(hq);
            have_concept_t = concept_pre_t.defined();
        }
        Tensor branch_scale;
        if (branch_h.defined())
            branch_scale = t("long_branch.out_alpha") * t("long_branch.res_gate");
        if (profile_gen) {
            prof_super += now_ms() - enc_t0;
            enc_t0 = now_ms();
        }
        // Trained base read systems (definition memories + 262k concept lexicon)
        // were omitted from earlier generation; evaluate them once per byte and
        // add their exact conditional bit-tree contributions.
        auto read_comps = prepare_generation_reads(hc);
        if (profile_gen) {
            prof_readprep += now_ms() - enc_t0;
            enc_t0 = now_ms();
        }
        // Evaluate byte-logit read components for the visited bit-tree prefix
        // directly on CPU (tiny [256] vectors) instead of expanding all 255
        // tree nodes through GPU logsumexp/gathers every byte.
        struct HostReadComp {
            vector<float> bl;
            vector<float> sc;
        };
        vector<HostReadComp> hreads;
        hreads.reserve(read_comps.size());
        for (const auto& c : read_comps) {
            auto blc = c.first.to(torch::kCPU, torch::kFloat32).contiguous();
            auto scc = c.second.to(torch::kCPU, torch::kFloat32).contiguous();
            HostReadComp hr;
            const float* bp = blc.data_ptr<float>();
            const float* sp = scc.data_ptr<float>();
            hr.bl.assign(bp, bp + blc.numel());
            hr.sc.assign(sp, sp + scc.numel());
            hreads.push_back(std::move(hr));
        }
        auto extra_bit_logit = [&](int b, int64_t prefix) -> float {
            int width = 256 >> b;
            int half = width >> 1;
            int lo = (int)prefix * width;
            int hi = lo + half;
            int end = lo + width;
            double total = 0.0;
            for (const auto& hr : hreads) {
                if ((int)hr.bl.size() < 256) continue;
                const float* p = hr.bl.data();
                auto lse_range = [&](int a, int e) {
                    float mx = p[a];
                    for (int i = a + 1; i < e; ++i)
                        if (p[i] > mx) mx = p[i];
                    double sum = 0.0;
                    for (int i = a; i < e; ++i)
                        sum += std::exp((double)p[i] - (double)mx);
                    return (double)mx + std::log(sum);
                };
                double l0 = lse_range(lo, hi);
                double l1 = lse_range(hi, end);
                float scale = hr.sc.empty() ? 1.0f
                              : (hr.sc.size() == 1 ? hr.sc[0]
                                                   : hr.sc[(size_t)b]);
                total += (l1 - l0) * (double)scale;
            }
            return (float)total;
        };
        if (profile_gen) {
            prof_readeval += now_ms() - enc_t0;
            enc_t0 = now_ms();
        }
        if (gopt.greedy || !gopt.byte_decode) {
            auto prefix = torch::zeros({1, 1, 8}, opts);
            auto nxt = torch::zeros({1, 1, 8}, opts);
            auto hc_head_u = lin(hc.to(torch::kFloat32), "bit_core.bit_head.h_proj");
            Tensor branch_head_u;
            if (branch_h.defined())
                branch_head_u = lin(branch_h.to(torch::kFloat32),
                                    "long_branch.bit_head.h_proj");
            int byte_val = 0, prefix_val = 0;
            for (int b = 0; b < 8; ++b) {
                auto cl_b = bit_head_one(hc, "bit_core.bit_head", prefix,
                                         nullptr, b, &hc_head_u);
                auto cl = torch::zeros({1, 1, 8}, opts);
                cl.select(2, b).copy_(cl_b.reshape({1, 1}));
                const Tensor* icl_ptr = icl_last.defined() ? &icl_last : nullptr;
                const Tensor* parse_ptr = parse_last.defined() ? &parse_last : nullptr;
                auto fl = fusion_forward_projected(
                    pc, pn, pb, prefix, cl, Tensor(), Tensor(), last_bits,
                    branch_h, thought_state, nullptr, nullptr,
                    have_sp_t ? &sp_t : nullptr,
                    have_concept_t ? &concept_pre_t : nullptr, nullptr, b,
                    icl_ptr, parse_ptr);
                auto logit_t = fl.slice(2, b, b + 1).reshape({1});
                if (branch_h.defined()) {
                    auto bl_b = bit_head_one(branch_h, "long_branch.bit_head",
                                             prefix, nullptr, b, &branch_head_u);
                    logit_t = logit_t + bl_b.reshape({1}) *
                                            branch_scale.to(logit_t.dtype());
                }
                float logit = logit_t.item<float>() +
                              extra_bit_logit(b, (int64_t)prefix_val);
                float bitv = 0.0f;
                if (gopt.greedy) {
                    bitv = logit > 0.0f ? 1.0f : 0.0f;
                } else {
                    float prob = 1.0f / (1.0f + std::exp(-logit / temp));
                    bitv = ((float)urd(rng) < prob) ? 1.0f : 0.0f;
                }
                byte_val = (byte_val << 1) | (bitv > 0.5f ? 1 : 0);
                prefix_val = (prefix_val << 1) | (bitv > 0.5f ? 1 : 0);
                prefix.select(0, 0).select(0, 0).select(0, b).fill_(bitv);
                nxt.select(0, 0).select(0, 0).select(0, b).fill_(bitv);
            }
            if (profile_gen) {
                prof_bits += now_ms() - enc_t0;
                enc_t0 = now_ms();
            }
            out.push_back((uint8_t)byte_val);
            bits = torch::cat({bits, nxt}, 1);
            if (profile_gen) {
                prof_loop += now_ms() - loop_t0;
                prof_steps++;
            }
            bool stop_nl = gopt.stop_on_newline &&
                           (int)(out.size() - (size_t)L) >= std::max(1, gopt.stop_min_bytes) &&
                           byte_val == '\n';
            if (stop_nl ||
                (gopt.stop_on_sentence &&
                 (int)(out.size() - (size_t)L) >= gopt.stop_min_bytes &&
                 (byte_val == '.' || byte_val == '!' || byte_val == '?')))
                break;
            continue;
        }
        // Exact 256-way byte distribution from the conditional bit tree.
        auto hc_head_u = lin(hc.to(torch::kFloat32), "bit_core.bit_head.h_proj");
        Tensor branch_head_u;
        if (branch_h.defined())
            branch_head_u = lin(branch_h.to(torch::kFloat32),
                                "long_branch.bit_head.h_proj");
        vector<double> logp(1, 0.0);
        for (int b = 0; b < 8; ++b) {
            int64_t K = 1LL << b;
            vector<float> prefv((size_t)K * 8, 0.0f);
            for (int64_t p = 0; p < K; ++p)
                for (int j = 0; j < b; ++j)
                    prefv[(size_t)p * 8 + j] = (float)((p >> (b - 1 - j)) & 1);
            auto pref = torch::from_blob(prefv.data(), {K, 1, 8},
                                         torch::TensorOptions().dtype(torch::kFloat32))
                            .clone().to(dev);
            auto pcK = pc.expand({K, 1, pc.size(2)}).contiguous();
            auto pnK = pn.expand({K, 1, pn.size(2)}).contiguous();
            auto pbK = pb.expand({K, 1, pb.size(2)}).contiguous();
            auto lbK = last_bits.expand({K, 1, 8}).contiguous();
            Tensor bhK;
            if (branch_h.defined())
                bhK = branch_h.expand({K, 1, branch_h.size(2)}).contiguous();
            auto cl_b = bit_head_one(hc, "bit_core.bit_head", pref, nullptr, b,
                                     &hc_head_u);
            auto cl = torch::zeros({K, 1, 8}, opts);
            cl.select(2, b).copy_(cl_b.reshape({K, 1}));
            const Tensor* icl_ptr = icl_last.defined() ? &icl_last : nullptr;
            const Tensor* parse_ptr = parse_last.defined() ? &parse_last : nullptr;
            auto fl = fusion_forward_projected(
                pcK, pnK, pbK, pref, cl, Tensor(), Tensor(), lbK, bhK,
                thought_state, nullptr, nullptr,
                have_sp_t ? &sp_t : nullptr,
                have_concept_t ? &concept_pre_t : nullptr, nullptr, b,
                icl_ptr, parse_ptr);
            auto lg = fl.select(2, b).reshape({K});
            if (branch_h.defined()) {
                auto bl_b = bit_head_one(branch_h, "long_branch.bit_head",
                                         pref, nullptr, b, &branch_head_u);
                lg = lg + bl_b.reshape({K}) * branch_scale.to(lg.dtype());
            }
            auto lgc = lg.to(torch::kCPU, torch::kFloat32).contiguous();
            const float* lp = lgc.data_ptr<float>();
            vector<double> nl(2 * (size_t)K);
            for (int64_t k = 0; k < K; ++k) {
                double z = (double)lp[k] +
                           (double)extra_bit_logit(b, k);
                if (!std::isfinite(z)) z = 0.0;
                double p1 = 1.0 / (1.0 + std::exp(-z));
                p1 = std::max(1e-12, std::min(1.0 - 1e-12, p1));
                nl[2 * (size_t)k] = logp[(size_t)k] + std::log(1.0 - p1);
                nl[2 * (size_t)k + 1] = logp[(size_t)k] + std::log(p1);
            }
            logp.swap(nl);
        }
        if (profile_gen) {
            prof_bits += now_ms() - enc_t0;
            enc_t0 = now_ms();
        }
        vector<int> counts(256, 0);
        size_t start_count = 0;
        if (gopt.repetition_window > 0 && out.size() > (size_t)gopt.repetition_window)
            start_count = out.size() - (size_t)gopt.repetition_window;
        for (size_t i = start_count; i < out.size(); ++i) counts[out[i]]++;
        vector<double> z(256, 0.0);
        double mx = -1e300;
        for (int v = 0; v < 256; ++v) {
            double s = logp[(size_t)v];
            if (counts[v] > 0) {
                if (gopt.repetition_penalty != 1.0f)
                    s = (s > 0.0) ? (s / gopt.repetition_penalty)
                                  : (s * gopt.repetition_penalty);
                s -= (double)gopt.frequency_penalty * counts[v];
                s -= (double)gopt.presence_penalty;
            }
            z[v] = s / (double)temp;
            if (z[v] > mx) mx = z[v];
        }
        vector<double> prob(256, 0.0);
        double sum = 0.0;
        for (int v = 0; v < 256; ++v) {
            prob[v] = std::exp(z[v] - mx);
            sum += prob[v];
        }
        if (sum <= 0.0 || !std::isfinite(sum)) {
            for (int v = 0; v < 256; ++v) prob[v] = 1.0 / 256.0;
        } else {
            for (int v = 0; v < 256; ++v) prob[v] /= sum;
        }
        if (gopt.utf8_clean) {
            double ok_sum = 0.0;
            int ok_n = 0;
            for (int v = 0; v < 256; ++v) {
                V74Utf8State nx;
                if (v74_utf8_step(u8state, (uint8_t)v, nx)) {
                    ok_sum += prob[v];
                    ++ok_n;
                } else {
                    prob[v] = 0.0;
                }
            }
            if (ok_sum <= 0.0 || !std::isfinite(ok_sum)) {
                for (int v = 0; v < 256; ++v) {
                    V74Utf8State nx;
                    prob[v] = v74_utf8_step(u8state, (uint8_t)v, nx) ? 1.0 : 0.0;
                }
                ok_sum = (double)ok_n;
            }
            if (ok_sum > 0.0)
                for (int v = 0; v < 256; ++v) prob[v] /= ok_sum;
        }
        if (gopt.min_p > 0.0f) {
            double mp = *std::max_element(prob.begin(), prob.end());
            double thr = (double)gopt.min_p * mp;
            for (int v = 0; v < 256; ++v) if (prob[v] < thr) prob[v] = 0.0;
        }
        if (gopt.top_k > 0 && gopt.top_k < 256) {
            vector<int> idx(256);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(),
                             [&](int a, int b) { return prob[a] > prob[b]; });
            for (int i = gopt.top_k; i < 256; ++i) prob[idx[(size_t)i]] = 0.0;
        }
        if (gopt.top_p < 1.0f && gopt.top_p > 0.0f) {
            vector<int> idx(256);
            std::iota(idx.begin(), idx.end(), 0);
            std::stable_sort(idx.begin(), idx.end(),
                             [&](int a, int b) { return prob[a] > prob[b]; });
            vector<char> keep(256, 0);
            double cum = 0.0;
            for (int v : idx) {
                if (prob[v] <= 0.0) continue;
                keep[v] = 1;
                cum += prob[v];
                if (cum >= (double)gopt.top_p) break;
            }
            for (int v = 0; v < 256; ++v) if (!keep[v]) prob[v] = 0.0;
        }
        if (gopt.no_repeat_ngram > 1 &&
            out.size() >= (size_t)(gopt.no_repeat_ngram - 1)) {
            int n = gopt.no_repeat_ngram;
            vector<double> saved = prob;
            bool any = false;
            for (int v = 0; v < 256; ++v) {
                if (prob[v] <= 0.0) continue;
                bool seen = false;
                for (size_t end = (size_t)n; end <= out.size() && !seen; ++end) {
                    bool match = true;
                    for (int j = 0; j < n - 1; ++j) {
                        if (out[end - (size_t)n + (size_t)j] !=
                            out[out.size() - (size_t)(n - 1) + (size_t)j]) {
                            match = false;
                            break;
                        }
                    }
                    if (match && out[end - 1] == (uint8_t)v) seen = true;
                }
                if (seen) prob[v] = 0.0;
                else any = true;
            }
            if (!any) prob = saved;
        }
        sum = 0.0;
        for (double p : prob) sum += p;
        int chosen = 0;
        if (sum <= 0.0 || !std::isfinite(sum)) {
            chosen = (int)(std::max_element(prob.begin(), prob.end()) - prob.begin());
        } else {
            double target = urd(rng) * sum;
            double acc = 0.0;
            for (int v = 0; v < 256; ++v) {
                acc += prob[v];
                if (target <= acc) { chosen = v; break; }
            }
            if (target > acc) chosen = 255;
        }
        out.push_back((uint8_t)chosen);
        if (gopt.utf8_clean) {
            V74Utf8State nx;
            if (v74_utf8_step(u8state, (uint8_t)chosen, nx)) u8state = nx;
            else u8state = V74Utf8State();
        }
        vector<float> nb(8);
        for (int k = 0; k < 8; ++k) nb[(size_t)k] = BIT_VAL[chosen][k];
        auto nxt = torch::from_blob(nb.data(), {1, 1, 8},
                                    torch::TensorOptions().dtype(torch::kFloat32))
                       .clone().to(dev);
        bits = torch::cat({bits, nxt}, 1);
        bool stop_nl2 = gopt.stop_on_newline &&
                        (int)(out.size() - (size_t)L) >= std::max(1, gopt.stop_min_bytes) &&
                        chosen == '\n';
        if (profile_gen) {
            prof_loop += now_ms() - loop_t0;
            prof_steps++;
        }
        if (stop_nl2 ||
            (gopt.stop_on_sentence &&
             (int)(out.size() - (size_t)L) >= gopt.stop_min_bytes &&
             (chosen == '.' || chosen == '!' || chosen == '?')))
            break;
    }
    if (profile_gen && prof_steps > 0) {
        std::cout << std::setprecision(3)
                  << "V74_GEN_PROFILE steps=" << prof_steps
                  << " ms_per_byte=" << prof_loop / prof_steps
                  << " enc=" << prof_enc / prof_steps
                  << " super=" << prof_super / prof_steps
                  << " readprep=" << prof_readprep / prof_steps
                  << " readeval=" << prof_readeval / prof_steps
                  << " bits=" << prof_bits / prof_steps << "\n";
    }
    if (gopt.stop_on_sentence && out.size() > (size_t)L) {
        auto boundary = [](uint8_t c) {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
                   c == '.' || c == '!' || c == '?' || c == ',' || c == ';' ||
                   c == ':' || c == ')' || c == ']' || c == '}' ||
                   c == '"' || c == '\'' || c == '`';
        };
        if (!boundary(out.back())) {
            size_t cut = out.size();
            while (cut > (size_t)L && !boundary(out[cut - 1])) --cut;
            out.resize(cut);
            while (out.size() > (size_t)L &&
                   (out.back() == ' ' || out.back() == '\t' ||
                    out.back() == '\n' || out.back() == '\r'))
                out.pop_back();
        }
    }
    return out;
}
std::pair<Tensor, Tensor> V74Model::long_branch_forward(
    const Tensor& input_bits, const Tensor& target_bits,
    const Tensor& retr_logits, const Tensor& retr_mask) const {
    int B = input_bits.size(0), T = input_bits.size(1);
    int R = cfg.lb.retrieval_channels;
    int dim = cfg.lb.dim, H = cfg.lb.n_heads, Dh = cfg.lb.head_dim;
    auto x = bit_encoder(input_bits, "long_branch.bit_encoder");
    Tensor retr_emb;
    if (cfg.lb.retrieval_inject && retr_logits.defined()) {
        auto r = retr_logits.to(torch::kFloat32);
        if (r.dim() == 3) r = r.unsqueeze(-2).expand({B, T, R, 8});
        auto& rmask = retrieval_rmask();
        r = r * rmask.reshape({1, 1, R, 1});
        if (retr_mask.defined()) r = r * retr_mask.to(torch::kFloat32).reshape({B, T, 1, 1});
        auto zero = torch::zeros_like(r.slice(1, 0, 1));
        auto r_hist = torch::cat({zero, r.slice(1, 0, T - 1)}, 1);
        auto r_flat = r_hist.reshape({B, T, R * 8});
        retr_emb = lin_nb(ln(r_flat, "long_branch.retr_norm"), "long_branch.retr_proj");
    }
    for (int i = 0; i < cfg.lb.n_layers; ++i) {
        if (retr_emb.defined())
            x = x + t("long_branch.retr_gates").select(0, i) * retr_emb;
        string p = "long_branch.blocks." + std::to_string(i);
        auto c = dwconv(ln(x, p + ".norm_conv"), p + ".conv", cfg.lb.conv_kernel);
        x = x + t(p + ".alpha_conv") * c;
        auto m = gla(ln(x, p + ".norm_mem"), p + ".mem", H, Dh, cfg.lb.chunk);
        x = x + t(p + ".alpha_mem") * m;
        auto ml = swiglu(ln(x, p + ".norm_mlp"), p + ".mlp");
        x = x + t(p + ".alpha_mlp") * ml;
    }
    for (int j = 0; j < (skip_long_ctx ? 0 : cfg.lb.long_ctx_layers); ++j) {
        if (retr_emb.defined())
            x = x + t("long_branch.retr_gates").select(0, cfg.lb.n_layers + j) * retr_emb;
        string p = "long_branch.long_blocks." + std::to_string(j);
        auto hm = ln(x, p + ".norm_mem");
        auto m = gla(hm, p + ".mem", H, Dh, cfg.lb.chunk);
        x = x + t(p + ".alpha_mem") * m;
        auto hl = ln(x, p + ".norm_mlp");
        auto ml = swiglu(hl, p + ".mlp");
        x = x + t(p + ".alpha_mlp") * ml;
    }
    if (!skip_long_dilation && cfg.lb.dilation_residual_layers > 0) {
        vector<int> dils = {1, 2, 4, 8, 16, 32, 64};
        auto dres = multiscale(x, "long_branch.dilation_residual", dim, dils,
                               cfg.lb.dilation_residual_windows,
                               cfg.lb.dilation_residual_mlp_hidden, 0, retr_emb);
        x = x + dres;
    }
    auto h = ln(x, "long_branch.norm_out");
    vector<Tensor> side;
    bool have_side = false;
    if (retr_logits.defined() && cfg.lb.retrieval_inject &&
        has("long_branch.retr_bit_proj.weight")) {
        auto r = retr_logits.to(torch::kFloat32);
        if (r.dim() == 3) r = r.unsqueeze(-2).expand({B, T, R, 8});
        auto& rmask = retrieval_rmask();
        r = r * rmask.reshape({1, 1, R, 1});
        if (retr_mask.defined()) r = r * retr_mask.to(torch::kFloat32).reshape({B, T, 1, 1});
        for (int b = 0; b < 8; ++b)
            side.push_back(lin_nb(r.select(3, b), "long_branch.retr_bit_proj"));
        have_side = true;
    }
    auto bh = bit_head(h, "long_branch.bit_head", target_bits,
                       have_side ? &side : nullptr);
    auto logits = t("long_branch.out_alpha") * bh;
    return {t("long_branch.res_gate") * logits, h};
}

std::pair<Tensor, Tensor> V74Model::forward_components(
    const Tensor& input_bits, const Tensor& target_bits,
    const Tensor& retr_logits, const Tensor& retr_mask,
    Tensor* thought_aux_out, Tensor* thought_state_out,
    Tensor* reason_out, Tensor* monitor_out, Tensor* meta_g_out,
    Tensor* pi_out) const {
    bool profile_train = std::getenv("V74_PROFILE_TRAIN") != nullptr;
    bool profile_sync = std::getenv("V74_PROFILE_FUSION") != nullptr;
    auto ptclock = []() {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    auto ptsync = [](const Tensor& x) {
        if (x.defined() && x.numel() > 0)
            (void)x.flatten().slice(0, 0, 1).item<float>();
    };
    double pt0 = profile_train ? ptclock() : 0.0;
    auto core = bit_core_forward(input_bits, target_bits);
    auto h_core = core.first;
    auto core_logits = core.second;
    if (profile_sync) ptsync(core_logits);
    double t_core = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    auto h_nt = nt_forward(input_bits);
    if (profile_sync) ptsync(h_nt);
    double t_nt = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    auto h_bt = bt_forward(input_bits);
    if (profile_sync) ptsync(h_bt);
    double t_bt = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    auto pc = lin_nb(h_core, "fusion.core_proj");
    auto pn = lin_nb(h_nt, "fusion.nt_proj");
    auto pb = lin_nb(h_bt, "fusion.bt_proj");
    if (training) {
        pc = drop(pc, 0.15f);
        pn = drop(pn, 0.15f);
        pb = drop(pb, 0.15f);
    }
    double t_proj = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    Tensor long_hidden;
    Tensor branch_logits;
    if (cfg.lb.dim > 0) {
        if (cfg.lb.mode != "logits")
            throw std::runtime_error("v74 adapter: hidden-mode long branch not ported");
        auto lbr = long_branch_forward(input_bits, target_bits, retr_logits, retr_mask);
        branch_logits = lbr.first;
        long_hidden = lbr.second;
        if (!has("fusion.long_proj.weight")) long_hidden = Tensor();
        if (profile_sync) ptsync(branch_logits);
    }
    double t_long = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    auto final_logits = fusion_forward_projected(
        pc, pn, pb, target_bits, core_logits, retr_logits, retr_mask,
        input_bits, long_hidden, Tensor(), thought_state_out, thought_aux_out,
        nullptr, nullptr, reason_out, -1, nullptr, nullptr, monitor_out,
        meta_g_out, pi_out);
    double t_fusion = profile_train ? ptclock() - pt0 : 0.0;
    if (profile_train) pt0 = ptclock();
    final_logits = final_logits + defmem_read(h_core, target_bits, "definition_memory", cfg.dm1);
    final_logits = final_logits + defmem_read(h_core, target_bits, "definition_memory2", cfg.dm2);
    if (!concept_param_backed()) final_logits = final_logits + lex_read(h_core, target_bits);
    if (branch_logits.defined()) final_logits = final_logits + branch_logits;
    if (profile_train) {
        double t_mem = ptclock() - pt0;
        std::cout << std::setprecision(4)
                  << "V74_FWD_PROFILE core=" << t_core << " nt=" << t_nt
                  << " bt=" << t_bt << " proj=" << t_proj
                  << " long=" << t_long << " fusion=" << t_fusion
                  << " mem=" << t_mem << " total="
                  << (t_core + t_nt + t_bt + t_proj + t_long + t_fusion + t_mem)
                  << "\n" << std::flush;
    }
    return {final_logits, core_logits};
}

static Tensor causal_bayesian_probability_mix(
    const Tensor& expert_logits, const Tensor& target_bits,
    const vector<float>& prior_log_weights, float alpha, float gamma,
    int chunk = 256) {
    int B = expert_logits.size(0), E = expert_logits.size(1);
    int T = expert_logits.size(2);
    auto z = expert_logits.to(torch::kFloat32).clamp(-30.0f, 30.0f);
    auto y = target_bits.to(torch::kFloat32);
    int N = T * 8;
    auto zf = z.reshape({B, E, N});
    auto yf = y.reshape({B, N});
    auto logsig = [](const Tensor& x) { return -torch::softplus(-x); };
    auto ll = logsig(zf) * yf.unsqueeze(1) +
              logsig(-zf) * (1.0f - yf.unsqueeze(1));
    int C = chunk;
    int Np = ((N + C - 1) / C) * C;
    if (Np > N) {
        auto pad = torch::zeros({B, E, Np - N}, ll.options());
        ll = torch::cat({ll, pad}, 2);
    }
    int nC = Np / C;
    ll = ll.reshape({B, E, nC, C});
    float a = alpha;
    float gam = (float)std::min(std::max((double)gamma, 1e-4), 0.999999);
    Tensor r;
    if (prior_log_weights.empty()) {
        r = torch::zeros({B, E}, zf.options());
    } else {
        auto pr = torch::tensor(prior_log_weights,
                                torch::TensorOptions().dtype(torch::kFloat32))
                      .to(zf.device()).reshape({1, E}).expand({B, E});
        r = pr.clone();
    }
    auto k = torch::arange(C, zf.options());
    double logg = std::log((double)gam);
    auto gpow = torch::exp(k * (float)logg);
    auto diff = k.reshape({C, 1}) - k.reshape({1, C}) - 1.0f;
    auto W = torch::where(diff >= 0, torch::exp(diff.clamp_min(0.0f) * (float)logg),
                          torch::zeros({}, zf.options()));
    auto Wt = W.t().contiguous();
    auto v = torch::exp((C - 1.0f - k) * (float)logg);
    double gC = std::exp((double)C * logg);
    vector<Tensor> outs;
    double ga = (double)gam * (double)a;
    for (int c = 0; c < nC; ++c) {
        auto llc = ll.select(2, c);
        auto weighted = torch::matmul(llc, Wt);
        outs.push_back(gpow.reshape({1, 1, C}) * r.unsqueeze(-1) +
                       (float)ga * weighted);
        auto dot = (llc * v.reshape({1, 1, C})).sum(-1);
        r = (float)gC * r + (float)ga * dot;
    }
    auto raw = torch::cat(outs, -1).slice(2, 0, N);
    auto w = torch::softmax(raw, 1);
    auto p = torch::sigmoid(zf);
    auto pm = (w * p).sum(1).clamp(1e-7f, 1.0f - 1e-7f);
    auto mix = torch::log(pm / (1.0f - pm));
    return mix.reshape({B, T, 8}).contiguous();
}

static int cls5_v74(uint8_t c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}
static vector<float> online_residual_mix_v74(
    const vector<float>& base_logits, const vector<float>& core_logits,
    const vector<float>& retr_logits, const vector<int>& retr_mask,
    const vector<float>& target_bits, int N, int T, int C,
    double lr, int buckets, int initial_prev_byte, double base_lr_mult,
    double bias_lr_mult, double grad_decay) {
    if (N <= 0 || T <= 0 || buckets < 1 || buckets > 8) return {};
    const int E = 2 + C + 1;
    vector<float> out((size_t)N * T * 8, 0.0f);
    for (int row = 0; row < N; ++row) {
        vector<double> W((size_t)8 * buckets * E, 0.0);
        vector<double> G((size_t)8 * buckets * E, 1e-6);
        for (int b = 0; b < 8; ++b)
            for (int bk = 0; bk < buckets; ++bk)
                W[((size_t)b * buckets + bk) * E + 0] = 1.0;
        vector<double> x(E);
        const float* brow = base_logits.data() + (size_t)row * T * 8;
        const float* crow = core_logits.data() + (size_t)row * T * 8;
        const float* rrow = retr_logits.data() + (size_t)row * T * C * 8;
        const float* yrow = target_bits.data() + (size_t)row * T * 8;
        int prev_byte = initial_prev_byte & 255;
        for (int t = 0; t < T; ++t) {
            int bk = cls5_v74((uint8_t)prev_byte) % buckets;
            int cur_byte = 0;
            for (int b = 0; b < 8; ++b) {
                int e = 0;
                double bv = (double)brow[(size_t)t * 8 + b];
                if (!std::isfinite(bv)) bv = 0.0;
                bv = std::max(-60.0, std::min(60.0, bv));
                x[e++] = bv;
                double cv = (double)crow[(size_t)t * 8 + b];
                if (!std::isfinite(cv)) cv = 0.0;
                cv = std::max(-60.0, std::min(60.0, cv));
                x[e++] = cv;
                for (int c = 0; c < C; ++c, ++e) {
                    double rv = 0.0;
                    if (retr_mask.empty() || retr_mask[c]) {
                        rv = (double)rrow[((size_t)t * C + c) * 8 + b];
                        if (!std::isfinite(rv)) rv = 0.0;
                        rv = std::max(-60.0, std::min(60.0, rv));
                    }
                    x[e] = rv;
                }
                x[e++] = 1.0;
                size_t si = ((size_t)b * buckets + bk) * E;
                double* w = &W[si];
                double* g2 = &G[si];
                double z = 0.0;
                for (int ee = 0; ee < E; ++ee) z += w[ee] * x[ee];
                if (z > 20.0) z = 20.0;
                if (z < -20.0) z = -20.0;
                out[((size_t)row * T + t) * 8 + b] = (float)z;
                double y = (double)yrow[(size_t)t * 8 + b];
                double p = 1.0 / (1.0 + std::exp(-z));
                double err = y - p;
                for (int ee = 0; ee < E; ++ee) {
                    double xe = x[ee];
                    g2[ee] = g2[ee] * grad_decay + xe * xe;
                    double mult = (ee == 0) ? base_lr_mult
                                : ((ee == E - 1) ? bias_lr_mult : 1.0);
                    double nw = w[ee] + lr * mult * err * xe /
                                           std::sqrt(g2[ee] + 1e-5);
                    if (nw > 12.0) nw = 12.0;
                    if (nw < -12.0) nw = -12.0;
                    w[ee] = nw;
                }
                int yb = (y > 0.5) ? 1 : 0;
                cur_byte = (cur_byte << 1) | yb;
            }
            prev_byte = cur_byte;
        }
    }
    return out;
}

static std::pair<double, vector<double>> bpb_v74(const Tensor& logits,
                                                 const Tensor& tgt) {
    auto lf = logits.to(torch::kCPU, torch::kFloat32).contiguous();
    auto yf = tgt.to(torch::kCPU, torch::kFloat32).contiguous();
    // stable binary cross entropy with logits, summed over bit dim
    auto zero = torch::zeros_like(lf);
    auto maxv = torch::maximum(lf, zero);
    auto bce = maxv - lf * yf + torch::log1p(torch::exp(-lf.abs()));
    auto per_pos = bce.sum(-1).reshape({-1}) / (float)std::log(2.0);
    int L = (int)per_pos.size(0) + 1;
    vector<double> segs;
    double mean = 0.0;
    auto vals = per_pos;
    if (L == 8192) {
        // prepend fixed 8.0 for byte 0
        auto first = torch::full({1}, 8.0f, per_pos.options());
        auto all = torch::cat({first, per_pos}, 0).reshape({4, 2048});
        mean = all.mean().item<double>();
        auto sm = all.mean(1).to(torch::kCPU).contiguous();
        const float* sp = sm.data_ptr<float>();
        for (int i = 0; i < 4; ++i) segs.push_back((double)sp[i]);
    } else {
        double sum = 8.0;
        const float* vp = per_pos.data_ptr<float>();
        for (int i = 0; i < (int)per_pos.numel(); ++i) sum += (double)vp[i];
        mean = sum / (double)L;
        segs.push_back(mean);
    }
    return {mean, segs};
}

static float max_abs_diff(const Tensor& a, const Tensor& b) {
    if (a.sizes() != b.sizes())
        throw std::runtime_error("tensor shape mismatch in parity comparison");
    return (a.to(torch::kFloat32).to(torch::kCPU) -
            b.to(torch::kFloat32).to(torch::kCPU)).abs().max().item<float>();
}

static Tensor bytes_to_bits_v74(const vector<uint8_t>& bytes, int T,
                                torch::Device dev, vector<float>& out_inp,
                                vector<float>& out_tgt) {
    raw_to_bit_pair(bytes, 1, T, out_inp, out_tgt);
    return float_vec_tensor(out_tgt, 1, T, dev);
}

static vector<int> cfg_extra_channels(const Args& args) {
    if (!args.has("online-residual-extra-channels")) return {6, 43, 45};
    string s = args.get("online-residual-extra-channels", "");
    vector<int> out;
    std::stringstream ss(s);
    string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        out.push_back(std::stoi(tok));
    }
    return out;
}

static vector<uint8_t> v74_read_file_bytes(const string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    int64_t sz = (int64_t)f.tellg();
    f.seekg(0);
    vector<uint8_t> buf((size_t)std::max<int64_t>(0, sz));
    if (sz > 0) f.read((char*)buf.data(), (std::streamsize)sz);
    if (!f) throw std::runtime_error("read failed for " + path);
    return buf;
}

static vector<vector<uint8_t>> v74_split_lines(const vector<uint8_t>& raw,
                                               int64_t min_len, int64_t max_len) {
    vector<vector<uint8_t>> lines;
    size_t start = 0;
    for (size_t i = 0; i <= raw.size(); ++i) {
        if (i == raw.size() || raw[i] == '\n') {
            int64_t len = (int64_t)(i - start);
            if (len >= min_len && (max_len <= 0 || len <= max_len))
                lines.emplace_back(raw.begin() + start, raw.begin() + i);
            start = i + 1;
        }
    }
    return lines;
}

static void v74_shuffle_lines(vector<vector<uint8_t>>& lines, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::shuffle(lines.begin(), lines.end(), rng);
}

static Tensor v74_byte_targets(const vector<uint8_t>& line, torch::Device dev) {
    int64_t T = (int64_t)line.size() - 1;
    if (T <= 0) return torch::empty({1, 0}, torch::TensorOptions().dtype(torch::kLong).device(dev));
    vector<int64_t> tv((size_t)T);
    for (int64_t i = 0; i < T; ++i) tv[(size_t)i] = (int64_t)line[(size_t)i + 1];
    return torch::from_blob(tv.data(), {1, T},
                            torch::TensorOptions().dtype(torch::kLong))
        .clone().to(dev);
}

static void v74_make_bit_tensors(const vector<uint8_t>& raw, int64_t off, int64_t T,
                                 torch::Device dev, Tensor& inp, Tensor& tgt) {
    if (off < 0 || T <= 0 || off + T + 1 > (int64_t)raw.size())
        throw std::runtime_error("v74 bit sample out of range");
    vector<uint8_t> seg(raw.begin() + off, raw.begin() + off + T + 1);
    vector<float> iv, tv;
    raw_to_bit_pair(seg, 1, (int)T, iv, tv);
    inp = float_vec_tensor(iv, 1, (int)T, dev);
    tgt = float_vec_tensor(tv, 1, (int)T, dev);
}

static Tensor v74_cache_tensor(const string& path, const string& key,
                               torch::Device dev) {
    if (file_is_zip(path)) return npz_load_tensor(path, key, dev);
    Cfg dummy;
    std::map<string, Tensor> raw;
    read_raw_file(path, raw, dummy);
    auto it = raw.find(key);
    if (it == raw.end())
        throw std::runtime_error("retrieval cache missing key: " + key);
    return it->second.to(dev);
}

static void v74_build_retrieval_features(const vector<uint8_t>& segbytes, int N, int T,
                                         const string& mask_path, long long cal_lo,
                                         long long cal_hi, long long holdout,
                                         int channels, vector<float>& out_feats) {
    if (N <= 0 || T <= 1 || (int)segbytes.size() != N * T)
        throw std::runtime_error("v74-build-retrieval: invalid segment shape");
    if (channels != 40 && channels != 56)
        throw std::runtime_error("v74-build-retrieval: --channels must be 40 or 56");
    long long NB = (long long)N * T;
    const unsigned char* q = segbytes.data();
    vector<int> meta((size_t)NB, 0);
    auto check_rc = [&](int rc, const char* what) {
        if (rc != 0) throw std::runtime_error(string("retrieval kernel failed: ") + what +
                                              " rc=" + std::to_string(rc));
    };
    const int legacy_orders[7] = {2, 4, 6, 8, 10, 12, 16};
    const int char_orders[12] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32};
    const double legacy_alpha[14] = {1,1,1,1,1,1,1, 2,2,2,2,2,2,2};
    const double char_alpha[36] = {-8,-8,-8,-8,-8,-8,-8,-8,-8,-8,-8,-8,
                                   -16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,
                                   4,4,4,4,4,4,4,4,4,4,4,4};
    const double word4[4] = {-4.0, -4.0, -2.0, -4.0};
    vector<float> old_ctx((size_t)(2 * NB * 8), 0.0f);
    vector<float> old_wb((size_t)(NB * 8), 0.0f);
    vector<float> new_ctx((size_t)(3 * NB * 8), 0.0f);
    vector<float> wbits((size_t)(4 * NB * 8), 0.0f);
    check_rc(v74retr_corpus::sscf_corpus_context_matrix_scan(
                 mask_path.c_str(), cal_lo, cal_hi, holdout, N, T, q,
                 7, legacy_orders, 2, legacy_alpha,
                 old_ctx.data(), meta.data()), "context_matrix(legacy)");
    check_rc(v74retr_corpus::sscf_corpus_context_matrix_scan(
                 mask_path.c_str(), cal_lo, cal_hi, holdout, N, T, q,
                 12, char_orders, 3, char_alpha,
                 new_ctx.data(), meta.data()), "context_matrix(char)");
    const double wb_beta[1] = {0.02};
    int rc = v74retr_corpus::sscf_corpus_word_bigram_scan(
        mask_path.c_str(), cal_lo, cal_hi, holdout, N, T, q, 16,
        1, wb_beta, old_wb.data(), meta.data());
    if (rc != 0 && rc != 3 && rc != 5)
        throw std::runtime_error("retrieval kernel failed: word_bigram rc=" + std::to_string(rc));
    check_rc(v74retr_corpus::sscf_corpus_wordngram_scan(
                 mask_path.c_str(), cal_lo, cal_hi, holdout, N, T, q, 16,
                 4, word4, wbits.data(), meta.data()), "wordngram");
    const int adapt_orders_1[12] = {1,2,3,4,5,6,8,10,12,16,24,32};
    const double adapt_alphas_1[3] = {-4.0, -8.0, -16.0};
    const int adapt_orders_2[12] = {1,2,3,4,5,6,8,10,12,16,24,32};
    const double adapt_alphas_2[4] = {-2.0, -3.0, -6.0, -12.0};
    const int adapt_orders_3[8] = {1,2,3,4,6,8,12,16};
    const double adapt_alphas_3[3] = {-2.0, -4.0, -8.0};
    vector<float> adapt((size_t)(10 * NB * 8), 0.0f);
    check_rc(v74retr_corpus::sscf_corpus_adaptive_scan(
                 1, (int)NB, q, 12, adapt_orders_1, 3, adapt_alphas_1,
                 adapt.data(), meta.data()), "adaptive1");
    check_rc(v74retr_corpus::sscf_corpus_adaptive_scan(
                 1, (int)NB, q, 12, adapt_orders_2, 4, adapt_alphas_2,
                 adapt.data() + (size_t)3 * NB * 8, meta.data()), "adaptive2");
    check_rc(v74retr_corpus::sscf_corpus_adaptive_scan(
                 1, (int)NB, q, 8, adapt_orders_3, 3, adapt_alphas_3,
                 adapt.data() + (size_t)7 * NB * 8, meta.data()), "adaptive3");
    const double local_alphas[12] = {-4,-6,-8,-4,-6,-8,-4,-6,-8,-4,-6,-8};
    const double local_wlocals[12] = {0,0,0, 1,1,1, 2,2,2, 4,4,4};
    vector<float> local((size_t)(12 * NB * 8), 0.0f);
    check_rc(v74retr_local::sscf_corpus_local_mix_scan(
                 mask_path.c_str(), cal_lo, cal_hi, holdout, 1, (int)NB, q,
                 12, char_orders, 12, local_alphas, local_wlocals,
                 local.data(), meta.data()), "corpus_local_mix");
    auto channel_ptr40 = [&](int ch) -> const float* {
        if (ch < 2) return old_ctx.data() + (size_t)ch * NB * 8;
        if (ch < 3) return old_wb.data();
        if (ch < 6) return new_ctx.data() + (size_t)(ch - 3) * NB * 8;
        if (ch < 10) return wbits.data() + (size_t)(ch - 6) * NB * 8;
        if (ch < 20) return adapt.data() + (size_t)(ch - 10) * NB * 8;
        return local.data() + (size_t)(ch - 20) * NB * 8;
    };
    vector<float> base_in((size_t)(NB * 32 * 8), 0.0f);
    for (long long pos = 0; pos < NB; ++pos)
        for (int ch = 0; ch < 32; ++ch) {
            const float* src = channel_ptr40(ch);
            for (int bit = 0; bit < 8; ++bit)
                base_in[((size_t)pos * 32 + (size_t)ch) * 8 + (size_t)bit] =
                    src[(size_t)pos * 8 + (size_t)bit];
        }
    int base_mask32[32];
    for (int i = 0; i < 32; ++i) base_mask32[i] = (i == 5) ? 0 : 1;
    const int mix_buckets[8] = {5, 2, 5, 4, 1, 1, 1, 1};
    const int mix_kinds[8] = {1, 3, 1, 2, 142, 137, 144, 145};
    const double mix_lrs[8] = {0.04, 0.05, 0.07, 0.04, 0, 0, 0, 0};
    vector<float> mix_init((size_t)(8 * (32 + 14)), 0.0f);
    for (int b = 0; b < 8; ++b)
        for (int c = 0; c < 32; ++c)
            mix_init[(size_t)b * (32 + 14) + (size_t)c] = 1.0f / 32.0f;
    vector<float> online((size_t)(8 * NB * 8), 0.0f);
    check_rc(v74retr_online::sscf_online_mixer_scan(
                 1, (int)NB, q, 32, base_in.data(), base_mask32, 8,
                 mix_buckets, mix_kinds, mix_lrs, mix_init.data(),
                 online.data(), meta.data()), "online_mixer");
    vector<float> feats40((size_t)(NB * 40 * 8), 0.0f);
    for (long long pos = 0; pos < NB; ++pos) {
        for (int ch = 0; ch < 32; ++ch) {
            const float* src = channel_ptr40(ch);
            for (int bit = 0; bit < 8; ++bit)
                feats40[((size_t)pos * 40 + (size_t)ch) * 8 + (size_t)bit] =
                    src[(size_t)pos * 8 + (size_t)bit];
        }
        for (int m = 0; m < 8; ++m) {
            const float* src = online.data() + (size_t)m * NB * 8;
            for (int bit = 0; bit < 8; ++bit)
                feats40[((size_t)pos * 40 + (size_t)(32 + m)) * 8 + (size_t)bit] =
                    src[(size_t)pos * 8 + (size_t)bit];
        }
    }
    if (channels == 40) {
        out_feats.swap(feats40);
        return;
    }
    int base_mask40[40];
    for (int i = 0; i < 40; ++i) base_mask40[i] = (i == 5) ? 0 : 1;
    const int rich_buckets[16] = {1,1,1,1,1,1,5,5,8,4,8,8,8,10,12,8};
    const int rich_kinds[16] = {165,166,167,148,152,154,1,1,1,2,5,8,9,1,5,2};
    const double rich_lrs[16] = {0,0,0,0,0,0,0.03,0.05,0.04,0.05,0.05,0.04,0.04,0.04,0.03,0.07};
    const int rich_experts = 40 + 29;
    vector<float> rich_init((size_t)(8 * rich_experts), 0.0f);
    int active = 0;
    for (int c = 0; c < 40; ++c) if (base_mask40[c]) ++active;
    if (active <= 0) active = 1;
    for (int b = 0; b < 8; ++b)
        for (int c = 0; c < 40; ++c)
            if (base_mask40[c])
                rich_init[(size_t)b * rich_experts + (size_t)c] = 1.0f / (float)active;
    vector<float> rich16((size_t)(16 * NB * 8), 0.0f);
    check_rc(v74retr_rich::sscf_rich_retrieval_scan(
                 1, (int)NB, q, 40, feats40.data(), base_mask40, 16,
                 rich_buckets, rich_kinds, rich_lrs, rich_init.data(),
                 rich16.data()), "rich_retrieval");
    out_feats.assign((size_t)(NB * 56 * 8), 0.0f);
    for (long long pos = 0; pos < NB; ++pos) {
        for (int ch = 0; ch < 40; ++ch)
            for (int bit = 0; bit < 8; ++bit)
                out_feats[((size_t)pos * 56 + (size_t)ch) * 8 + (size_t)bit] =
                    feats40[((size_t)pos * 40 + (size_t)ch) * 8 + (size_t)bit];
        for (int ch = 0; ch < 16; ++ch) {
            const float* src = rich16.data() + (size_t)ch * NB * 8;
            for (int bit = 0; bit < 8; ++bit)
                out_feats[((size_t)pos * 56 + (size_t)(40 + ch)) * 8 + (size_t)bit] =
                    src[(size_t)pos * 8 + (size_t)bit];
        }
    }
}

static void v74_append_utf8(string& out, uint32_t cp) {
    if (cp <= 0x7F) out.push_back((char)cp);
    else if (cp <= 0x7FF) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}
static uint32_t v74_utf8_one(const uint8_t* p, size_t n, size_t& i) {
    if (i >= n) throw std::runtime_error("utf8: truncated");
    uint8_t b = p[i];
    if (b < 0x80) { ++i; return b; }
    int len = 0;
    uint32_t cp = 0;
    if (b >= 0xC2 && b <= 0xDF) { len = 2; cp = b & 0x1F; }
    else if (b >= 0xE0 && b <= 0xEF) { len = 3; cp = b & 0x0F; }
    else if (b >= 0xF0 && b <= 0xF4) { len = 4; cp = b & 0x07; }
    else throw std::runtime_error("utf8: invalid lead byte");
    if (i + (size_t)len > n) throw std::runtime_error("utf8: truncated sequence");
    for (int j = 1; j < len; ++j) {
        uint8_t c = p[i + (size_t)j];
        if ((c & 0xC0) != 0x80) throw std::runtime_error("utf8: bad continuation");
        cp = (cp << 6) | (c & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
        (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF))
        throw std::runtime_error("utf8: invalid codepoint");
    i += (size_t)len;
    return cp;
}
static string v74_valid_utf8_text(const vector<uint8_t>& raw, size_t off = 0) {
    size_t i = off;
    while (i < raw.size()) {
        size_t before = i;
        (void)v74_utf8_one(raw.data(), raw.size(), i);
        (void)before;
    }
    return string((const char*)raw.data() + off, raw.size() - off);
}
static string v74_decode_text(const vector<uint8_t>& raw, const string& enc_in) {
    string enc = enc_in;
    size_t off = 0;
    if (enc == "auto") {
        if (raw.size() >= 3 && raw[0] == 0xEF && raw[1] == 0xBB && raw[2] == 0xBF) {
            enc = "utf-8"; off = 3;
        } else if (raw.size() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE) {
            enc = "utf-16le"; off = 2;
        } else if (raw.size() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF) {
            enc = "utf-16be"; off = 2;
        } else {
            enc = "utf-8";
        }
    } else if (enc == "utf-8" || enc == "utf8") {
        enc = "utf-8";
        if (raw.size() >= 3 && raw[0] == 0xEF && raw[1] == 0xBB && raw[2] == 0xBF) off = 3;
    } else if (enc == "utf-16le" || enc == "utf16le") {
        enc = "utf-16le";
        if (raw.size() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE) off = 2;
    } else if (enc == "utf-16be" || enc == "utf16be") {
        enc = "utf-16be";
        if (raw.size() >= 2 && raw[0] == 0xFE && raw[1] == 0xFF) off = 2;
    } else throw std::runtime_error("unknown encoding: " + enc_in);
    if (enc == "utf-8") return v74_valid_utf8_text(raw, off);
    bool le = (enc == "utf-16le");
    if (((raw.size() - off) & 1) != 0) throw std::runtime_error("utf16: odd byte count");
    string out;
    for (size_t i = off; i + 1 < raw.size(); i += 2) {
        uint16_t u = le ? (uint16_t)(raw[i] | ((uint16_t)raw[i + 1] << 8))
                        : (uint16_t)(((uint16_t)raw[i] << 8) | raw[i + 1]);
        uint32_t cp = u;
        if (u >= 0xD800 && u <= 0xDBFF) {
            if (i + 3 >= raw.size()) throw std::runtime_error("utf16: truncated surrogate");
            uint16_t u2 = le ? (uint16_t)(raw[i + 2] | ((uint16_t)raw[i + 3] << 8))
                             : (uint16_t)(((uint16_t)raw[i + 2] << 8) | raw[i + 3]);
            if (u2 < 0xDC00 || u2 > 0xDFFF) throw std::runtime_error("utf16: bad surrogate pair");
            cp = 0x10000 + (((uint32_t)(u - 0xD800) << 10) | (uint32_t)(u2 - 0xDC00));
            i += 2;
        } else if (u >= 0xDC00 && u <= 0xDFFF) {
            throw std::runtime_error("utf16: lone low surrogate");
        }
        v74_append_utf8(out, cp);
    }
    return out;
}
static vector<uint8_t> v74_encode_utf16(const vector<uint8_t>& utf8, bool le, bool bom) {
    vector<uint8_t> out;
    auto put16 = [&](uint16_t u) {
        if (le) { out.push_back((uint8_t)(u & 0xff)); out.push_back((uint8_t)(u >> 8)); }
        else { out.push_back((uint8_t)(u >> 8)); out.push_back((uint8_t)(u & 0xff)); }
    };
    if (bom) put16(0xFEFF);
    size_t i = 0;
    while (i < utf8.size()) {
        uint32_t cp = 0xFFFD;
        size_t before = i;
        try {
            cp = v74_utf8_one(utf8.data(), utf8.size(), i);
        } catch (...) {
            i = before + 1;
            cp = 0xFFFD;
        }
        if (cp <= 0xFFFF) put16((uint16_t)cp);
        else {
            cp -= 0x10000;
            put16((uint16_t)(0xD800 + (cp >> 10)));
            put16((uint16_t)(0xDC00 + (cp & 0x3FF)));
        }
    }
    return out;
}

static string v74_lower_ascii(const string& s) {
    string o = s;
    for (char& c : o) if (c >= 'A' && c <= 'Z') c = (char)(c + 32);
    return o;
}
static string v74_trim(const string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}
static bool v74_has_role_marker(const string& s) {
    string l = v74_lower_ascii(s);
    static const char* bad[] = {
        "user:", "assistant:", "mycelium:", "human:", "ai:", "system:",
        "customer :", "agent :", "<|", "###", "[/inst]", "as an ai",
        "language model", "i am an assistant", "i'm an assistant"
    };
    for (const char* b : bad) if (l.find(b) != string::npos) return true;
    return false;
}
static int v74_relevance_score(const string& s) {
    string l = v74_lower_ascii(s);
    static const char* terms[] = {
        "because", "therefore", "reason", "why", "suppose", "infer", "logic",
        "evidence", "argument", "consider", "consequence", "if ", "then ",
        "think", "thought", "believe", "belief", "know", "knowledge", "mind",
        "conscious", "awareness", "perceive", "perception", "experience",
        "remember", "memory", "imagine", "understanding", "understand",
        "decide", "decision", "choose", "choice", "plan", "solve", "problem",
        "feel", "feeling", "emotion", "emotional", "empathy", "compassion",
        "grief", "sadness", "joy", "fear", "anxiety", "love", "care",
        "tender", "pain", "pleasure", "comfort", "lonely", "loneliness",
        "anger", "shame", "guilt", "hope", "relief", "awe", "wonder",
        "body", "breath", "heart", "sensation", "embodied", "self", "identity",
        "other", "relationship", "trust", "kindness", "suffering", "healing"
    };
    int score = 0;
    for (const char* t : terms)
        if (l.find(t) != string::npos) ++score;
    return score;
}
static bool v74_clean_paragraph(string& s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    // drop control chars except newline/tab, collapse long blank runs
    string out;
    out.reserve(s.size());
    bool ws = false;
    for (unsigned char c : s) {
        if (c == 0 || (c < 32 && c != '\n' && c != '\t') || c == 127) continue;
        if (c == '\t') c = ' ';
        if (c == ' ' || c == '\n') {
            if (c == '\n') { if (!out.empty() && out.back() != '\n') out.push_back('\n'); ws = false; continue; }
            if (ws) continue;
            ws = true;
            out.push_back(' ');
        } else { out.push_back((char)c); ws = false; }
    }
    s = v74_trim(out);
    return !s.empty();
}
static bool v74_json_string_field(const string& line, const string& key, string& out) {
    string pat = "\"" + key + "\"";
    size_t p = line.find(pat);
    if (p == string::npos) return false;
    p = line.find(':', p + pat.size());
    if (p == string::npos) return false;
    p = line.find('"', p + 1);
    if (p == string::npos) return false;
    ++p;
    out.clear();
    while (p < line.size()) {
        char c = line[(size_t)p++];
        if (c == '"') return true;
        if (c != '\\') { out.push_back(c); continue; }
        if (p >= line.size()) return false;
        char e = line[(size_t)p++];
        if (e == 'n') out.push_back('\n');
        else if (e == 'r') out.push_back('\r');
        else if (e == 't') out.push_back('\t');
        else if (e == 'u' && p + 4 <= line.size()) {
            auto parse_hex4 = [&](size_t pos) -> int {
                int v = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = line[pos + (size_t)k];
                    v <<= 4;
                    if (h >= '0' && h <= '9') v += h - '0';
                    else if (h >= 'a' && h <= 'f') v += h - 'a' + 10;
                    else if (h >= 'A' && h <= 'F') v += h - 'A' + 10;
                    else return -1;
                }
                return v;
            };
            int hv = parse_hex4(p);
            if (hv < 0) return false;
            p += 4;
            uint32_t cp = (uint32_t)hv;
            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= line.size() &&
                line[(size_t)p] == '\\' && line[(size_t)p + 1] == 'u') {
                int lv = parse_hex4(p + 2);
                if (lv >= 0xDC00 && lv <= 0xDFFF) {
                    cp = 0x10000 + (((cp - 0xD800) << 10) |
                                    ((uint32_t)lv - 0xDC00));
                    p += 6;
                }
            }
            v74_append_utf8(out, cp);
        } else out.push_back(e);
    }
    return false;
}
static vector<string> v74_csv_fields(const string& line) {
    vector<string> fs;
    string cur;
    bool q = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (q) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') { cur.push_back('"'); ++i; }
                else q = false;
            } else cur.push_back(c);
        } else if (c == '"') q = true;
        else if (c == ',') { fs.push_back(cur); cur.clear(); }
        else cur.push_back(c);
    }
    fs.push_back(cur);
    return fs;
}

static double v74_eval_raw_slice(V74Model& model, const vector<uint8_t>& raw,
                                 int64_t off, int64_t len, torch::Device dev) {
    if (len < 2) throw std::runtime_error("v74 eval slice too short");
    int64_t T = len - 1;
    Tensor inp, tgt;
    v74_make_bit_tensors(raw, off, T, dev, inp, tgt);
    torch::NoGradGuard ng;
    bool old = model.training;
    bool old_approx = model.approx_concept;
    model.training = false;
    model.approx_concept = false;
    auto out = model.forward_components(inp, tgt, Tensor(), Tensor());
    auto bpb = bpb_v74(out.first, tgt);
    model.approx_concept = old_approx;
    model.training = old;
    return bpb.first;
}

struct V74SdftPair {
    string query;
    string demo;
};

static vector<V74SdftPair> v74_load_sdft_pairs(const vector<uint8_t>& raw,
                                              int64_t* skipped = nullptr) {
    string text(raw.begin(), raw.end());
    vector<V74SdftPair> out;
    vector<string> block;
    int64_t bad = 0;
    auto flush = [&]() {
        if (block.size() >= 2) {
            string q = v74_trim(block[0]);
            string d;
            for (size_t i = 1; i < block.size(); ++i) {
                if (!d.empty()) d.push_back('\n');
                d += v74_trim(block[i]);
            }
            if (!q.empty() && !d.empty() &&
                !v74_has_role_marker(q) && !v74_has_role_marker(d)) {
                out.push_back({q, d});
            } else {
                ++bad;
            }
        } else if (!block.empty()) {
            ++bad;
        }
        block.clear();
    };
    std::stringstream ss(text);
    string line;
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) flush();
        else block.push_back(line);
    }
    flush();
    if (skipped) *skipped = bad;
    return out;
}

static vector<uint8_t> v74_sdft_student_prompt(const V74SdftPair& p) {
    string q = p.query;
    while (!q.empty() && (q.back() == '\n' || q.back() == '\r' ||
                           q.back() == ' ' || q.back() == '\t'))
        q.pop_back();
    q.push_back('\n');
    return vector<uint8_t>(q.begin(), q.end());
}

static string v74_sdft_trim_line(string q) {
    while (!q.empty() && (q.back() == '\n' || q.back() == '\r' ||
                           q.back() == ' ' || q.back() == '\t'))
        q.pop_back();
    return q;
}

static vector<uint8_t> v74_sdft_teacher_prompt(const V74SdftPair& p,
                                               const string& style,
                                               const V74SdftPair* demo = nullptr) {
    string q = v74_sdft_trim_line(p.query);
    const V74SdftPair& d = demo ? *demo : p;
    string dq = v74_sdft_trim_line(d.query);
    string da = v74_sdft_trim_line(d.demo);
    string s;
    if (style == "paper") {
        s = q;
        s += "\n\nThis is an example for a response to the question:\n";
        if (demo && demo != &p) {
            s += dq;
            s += "\n";
        }
        s += da;
        s += "\n\nNow answer with a response of your own, including the thinking process:\n";
    } else {
        // In-distribution demonstration-conditioned teacher: a completed
        // demonstration Q/A block followed by the student query.
        s = dq;
        s += "\n";
        s += da;
        s += "\n\n";
        s += q;
        s += "\n";
    }
    return vector<uint8_t>(s.begin(), s.end());
}

static vector<string> v74_icl_words(const string& s) {
    vector<string> out;
    string cur;
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9')) {
            cur.push_back((char)((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c));
        } else if (!cur.empty()) {
            if (cur.size() >= 2) out.push_back(cur);
            cur.clear();
        }
    }
    if (cur.size() >= 2) out.push_back(cur);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

static double v74_icl_text_sim(const string& a, const string& b) {
    auto wa = v74_icl_words(a);
    auto wb = v74_icl_words(b);
    if (wa.empty() || wb.empty()) return 0.0;
    size_t i = 0, j = 0, inter = 0;
    while (i < wa.size() && j < wb.size()) {
        if (wa[i] == wb[j]) { ++inter; ++i; ++j; }
        else if (wa[i] < wb[j]) ++i;
        else ++j;
    }
    double denom = (double)(wa.size() + wb.size() - inter);
    return denom > 0.0 ? (double)inter / denom : 0.0;
}

static vector<size_t> v74_icl_nearest_demos(const vector<V74SdftPair>& pairs) {
    size_t n = pairs.size();
    vector<size_t> nn(n, 0);
    for (size_t i = 0; i < n; ++i) {
        double best = -1.0;
        size_t bestj = (i + 1) % n;
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            double s = v74_icl_text_sim(pairs[i].query, pairs[j].query) +
                       0.25 * v74_icl_text_sim(pairs[i].demo, pairs[j].demo);
            if (s > best) { best = s; bestj = j; }
        }
        nn[i] = bestj;
    }
    return nn;
}

static int64_t v74_sdft_bridge_offset(const Config& c) {
    int64_t Dm = 24;
    return 32 * 96 + 32 + (int64_t)c.fusion.deep_hid * 32 +
           (int64_t)c.fusion.hid * 32 + 8 * 32 + 8 * Dm + 8 + 9129 +
           3 + 5633 + 405;
}
static int64_t v74_icl_bridge_offset(const Config& c) {
    return v74_sdft_bridge_offset(c) + 128;
}
static int64_t v74_icl_adapter_size(const Config& c) {
    return 4 * 32 * (int64_t)c.fusion.hid + 2;
}
static int64_t v74_icl_bridge_projections_size() {
    return (32 * 32 + 32) + (64 * 64 + 64) + (32 * 32 + 32) +
           (96 * 96 + 96) + (32 * 32 + 32) + (7 * 7 + 7);
}
static int64_t v74_icl_extra_template_offset(const Config& c) {
    return v74_icl_bridge_offset(c) + v74_icl_adapter_size(c) +
           v74_icl_bridge_projections_size();
}
static int64_t v74_icl_total_tail_size(const Config& c) {
    return v74_icl_adapter_size(c) + v74_icl_bridge_projections_size() + 162;
}
static int64_t v74_parse_tail_offset(const Config& c) {
    return v74_icl_bridge_offset(c) + v74_icl_total_tail_size(c);
}
static int64_t v74_parse_tail_size(const Config& c) {
    return 32 * 193 + 32 + (int64_t)c.fusion.hid * 32 + 1;
}

static int run_v74_mode(const string& mode, const Args& args, torch::Device dev) {
    if (mode == "text-to-raw" || mode == "raw-to-text") {
        string in = args.get("in", args.get("raw", ""));
        string out = args.get("out", "");
        if (in.empty() || out.empty())
            throw std::runtime_error(mode + " requires --in and --out");
        auto raw = v74_read_file_bytes(in);
        if (mode == "text-to-raw") {
            string text = v74_decode_text(raw, args.get("encoding", "auto"));
            vector<uint8_t> b(text.begin(), text.end());
            write_bytes_file(out, b);
            std::cout << "TEXT_TO_RAW bytes=" << b.size() << " out=" << out << "\n";
        } else {
            string text = v74_decode_text(raw, args.get("in-encoding", "auto"));
            vector<uint8_t> utf8(text.begin(), text.end());
            string enc = args.get("encoding", "utf-8");
            vector<uint8_t> res;
            if (enc == "utf-16le" || enc == "utf16le")
                res = v74_encode_utf16(utf8, true, !args.has("no-bom"));
            else if (enc == "utf-16be" || enc == "utf16be")
                res = v74_encode_utf16(utf8, false, !args.has("no-bom"));
            else res = utf8;
            write_bytes_file(out, res);
            std::cout << "RAW_TO_TEXT bytes=" << res.size() << " encoding=" << enc
                      << " out=" << out << "\n";
        }
        return 0;
    }
    if (mode == "v74-curate-corpus") {
        string sources = args.get("sources", "");
        if (sources.empty())
            throw std::runtime_error("v74-curate-corpus requires --sources \"kind|path|weight[|encoding];...\"");
        string out_train = args.get("out-train", "");
        if (out_train.empty())
            throw std::runtime_error("v74-curate-corpus requires --out-train");
        string out_val = args.get("out-val", out_train + ".val");
        string out_utf16 = args.get("out-utf16", "");
        int64_t target_bytes = args.i("target-bytes", 4800000);
        double val_frac = args.f("val-frac", 0.08);
        int64_t utf16_stride = args.i("utf16-stride", 25);
        uint64_t seed = (uint64_t)args.i("seed", 7401);
        double source_skip_frac = args.f("source-skip-frac", 0.0f);
        if (source_skip_frac < 0.0 || source_skip_frac >= 0.99)
            throw std::runtime_error("v74-curate-corpus: --source-skip-frac must be 0..<0.99");
        struct CurSrc { string kind, path, enc; double weight = 1.0; double skip_frac = -1.0; };
        vector<CurSrc> srcs;
        double total_weight = 0.0;
        {
            std::stringstream ss(sources);
            string tok;
            while (std::getline(ss, tok, ';')) {
                tok = v74_trim(tok);
                if (tok.empty()) continue;
                vector<string> fs;
                size_t st = 0;
                for (size_t i = 0; i <= tok.size(); ++i) {
                    if (i == tok.size() || tok[i] == '|') {
                        fs.push_back(v74_trim(tok.substr(st, i - st)));
                        st = i + 1;
                    }
                }
                if (fs.size() < 2) continue;
                CurSrc s;
                s.kind = fs[0];
                s.path = fs[1];
                if (fs.size() >= 3 && !fs[2].empty()) s.weight = std::stod(fs[2]);
                if (fs.size() >= 4 && !fs[3].empty()) s.enc = fs[3];
                if (fs.size() >= 5 && !fs[4].empty()) s.skip_frac = std::stod(fs[4]);
                if (s.skip_frac >= 1.0) throw std::runtime_error("v74-curate-corpus: skip frac must be <1");
                if (s.weight <= 0.0) continue;
                total_weight += s.weight;
                srcs.push_back(s);
            }
        }
        if (srcs.empty() || total_weight <= 0.0)
            throw std::runtime_error("v74-curate-corpus: no valid sources");
        int64_t val_target = (int64_t)((double)target_bytes * val_frac);
        int64_t total_quota = target_bytes + val_target;
        vector<uint8_t> train_out, val_out, utf16_out;
        size_t train_bytes = 0, val_bytes = 0, accepted = 0, rejected = 0, duplicates = 0;
        std::unordered_set<uint64_t> seen;
        auto hash64 = [&](const string& s) {
            uint64_t h = 1469598103934665603ULL;
            for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            return h;
        };
        auto hex_bytes = [](const vector<uint8_t>& b) {
            static const char* hx = "0123456789ABCDEF";
            string o;
            for (size_t i = 0; i < b.size(); ++i) {
                if (i) o.push_back(' ');
                o.push_back(hx[b[i] >> 4]);
                o.push_back(hx[b[i] & 15]);
            }
            return o;
        };
        auto add_entry = [&](string text, const string& kind, int64_t& src_used,
                             int64_t src_quota) -> bool {
            if (src_used >= src_quota) return false;
            if (!v74_clean_paragraph(text)) { ++rejected; return false; }
            int64_t len = (int64_t)text.size();
            int64_t minlen = (kind == "ucd" || kind == "wordnet") ? 30
                             : (kind == "prose" ? 160 : (kind == "docs" ? 60 : 80));
            int64_t maxlen = (kind == "prose") ? 1200 : 1800;
            if (len < minlen || len > maxlen) { ++rejected; return false; }
            if (kind == "prose") {
                unsigned char c0 = (unsigned char)text[0];
                unsigned char cl = (unsigned char)text.back();
                bool ok0 = (c0 >= 'A' && c0 <= 'Z') || c0 == '"' ||
                           c0 == '\'' || c0 >= 0x80;
                bool ok1 = cl == '.' || cl == '!' || cl == '?' || cl == '"' ||
                           cl == '\'' || cl == ')' || cl >= 0x80;
                if (!ok0 || !ok1) { ++rejected; return false; }
            }
            if (v74_has_role_marker(text)) { ++rejected; return false; }
            string lt = v74_lower_ascii(text);
            if (lt.find("http://") != string::npos || lt.find("https://") != string::npos ||
                lt.find("www.") != string::npos || lt.find("<div") != string::npos ||
                lt.find("<span") != string::npos || lt.find("</") != string::npos ||
                lt.find("javascript:") != string::npos) { ++rejected; return false; }
            int score = v74_relevance_score(text);
            int need = (kind == "jsonl_qa" || kind == "ucd" ||
                        kind == "prose" || kind == "docs") ? 0 : 2;
            if (kind == "wordnet") need = 1;
            if (kind == "csv_empathetic") need = 2;
            if (kind == "text") need = 3;
            if (score < need) { ++rejected; return false; }
            // letter / printable sanity
            int letters = 0, nonspace = 0;
            for (unsigned char c : text) {
                if (c == ' ' || c == '\n' || c == '\t') continue;
                ++nonspace;
                if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0xC0) ++letters;
            }
            if (nonspace < 20 || letters * 100 < nonspace * 55) { ++rejected; return false; }
            uint64_t h = hash64(text);
            if (!seen.insert(h).second) { ++duplicates; return false; }
            bool to_val = val_bytes < (size_t)val_target &&
                          (int)(h % 100) < (int)std::round(val_frac * 100.0);
            vector<uint8_t>& dest = to_val ? val_out : train_out;
            dest.insert(dest.end(), text.begin(), text.end());
            dest.push_back('\n');
            dest.push_back('\n');
            if (to_val) val_bytes += len + 2;
            else train_bytes += len + 2;
            src_used += len + 2;
            ++accepted;
            if (!out_utf16.empty() && utf16_stride > 0 && (accepted % (size_t)utf16_stride) == 0) {
                bool le = (accepted / (size_t)utf16_stride) % 2 == 0;
                vector<uint8_t> utf8(text.begin(), text.end());
                utf8.push_back('\n');
                auto encb = v74_encode_utf16(utf8, le, true);
                utf16_out.insert(utf16_out.end(), encb.begin(), encb.end());
            }
            return true;
        };
        for (auto& s : srcs) {
            int64_t quota = (int64_t)((double)total_quota * s.weight / total_weight);
            int64_t used = 0;
            auto raw = v74_read_file_bytes(s.path);
            double skip_f = s.skip_frac >= 0.0 ? s.skip_frac : source_skip_frac;
            if (skip_f < 0.0) skip_f = 0.0;
            auto line_start_pos = [&](const string& text) -> size_t {
                if (skip_f <= 0.0) return 0;
                size_t pos = (size_t)((double)text.size() * skip_f);
                if (pos >= text.size()) return text.size();
                size_t nl = text.find('\n', pos);
                return nl == string::npos ? text.size() : nl + 1;
            };
            if (s.kind == "text" || s.kind == "wordnet" || s.kind == "prose") {
                string text = v74_decode_text(raw, s.enc.empty() ? "auto" : s.enc);
                size_t sp = line_start_pos(text);
                std::stringstream ls(text.substr(sp));
                string line;
                while (std::getline(ls, line) && used < quota) {
                    if (s.kind == "wordnet") {
                        line = v74_trim(line);
                        if (line.size() < 24) continue;
                        add_entry(line, s.kind, used, quota);
                    } else {
                        // split long lines on blank-ish boundaries already; keep line
                        add_entry(line, s.kind, used, quota);
                    }
                }
            } else if (s.kind == "docs") {
                string text = v74_decode_text(raw, s.enc.empty() ? "auto" : s.enc);
                size_t pos = 0;
                while (pos < text.size() && used < quota) {
                    size_t sep = text.find("\n\n", pos);
                    string para = text.substr(pos, sep == string::npos ? string::npos : sep - pos);
                    para = v74_trim(para);
                    if (!para.empty()) add_entry(para, s.kind, used, quota);
                    if (sep == string::npos) break;
                    pos = sep + 2;
                }
            } else if (s.kind == "ucd") {
                string text = v74_decode_text(raw, s.enc.empty() ? "auto" : s.enc);
                size_t sp = line_start_pos(text);
                std::stringstream ls(text.substr(sp));
                string line;
                while (std::getline(ls, line) && used < quota) {
                    if (line.empty()) continue;
                    vector<string> f;
                    size_t st = 0;
                    for (size_t i = 0; i <= line.size() && f.size() < 4; ++i) {
                        if (i == line.size() || line[i] == ';') {
                            f.push_back(line.substr(st, i - st));
                            st = i + 1;
                        }
                    }
                    if (f.size() < 3) continue;
                    uint32_t cp = 0;
                    bool ok = true;
                    for (char c : f[0]) {
                        int v = -1;
                        if (c >= '0' && c <= '9') v = c - '0';
                        else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
                        else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
                        else { ok = false; break; }
                        cp = (cp << 4) | (uint32_t)v;
                    }
                    if (!ok || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) continue;
                    string cat = f[2];
                    if (cat.empty() || cat[0] == 'C' || cat[0] == 'Z') continue;
                    string name = f[1];
                    if (name.empty() || name[0] == '<') continue;
                    string glyph;
                    if (cp != 0) v74_append_utf8(glyph, cp);
                    string gb = glyph;
                    if (gb.empty()) continue;
                    vector<uint8_t> u8(gb.begin(), gb.end());
                    auto le = v74_encode_utf16(u8, true, false);
                    auto be = v74_encode_utf16(u8, false, false);
                    char codebuf[16];
                    std::snprintf(codebuf, sizeof(codebuf), "%04X", cp);
                    string lineout;
                    lineout += "Unicode U+";
                    lineout += codebuf;
                    lineout += " ";
                    lineout += name;
                    lineout += " is a ";
                    lineout += cat;
                    lineout += " character. UTF-8 bytes: ";
                    lineout += hex_bytes(u8);
                    lineout += ". UTF-16LE bytes: ";
                    lineout += hex_bytes(le);
                    lineout += ". UTF-16BE bytes: ";
                    lineout += hex_bytes(be);
                    lineout += ". Glyph: ";
                    lineout += glyph;
                    lineout += ".";
                    add_entry(lineout, s.kind, used, quota);
                }
            } else if (s.kind == "jsonl_text" || s.kind == "jsonl_qa") {
                string text = v74_decode_text(raw, s.enc.empty() ? "auto" : s.enc);
                size_t sp = line_start_pos(text);
                std::stringstream ls(text.substr(sp));
                string line;
                while (std::getline(ls, line) && used < quota) {
                    if (line.empty()) continue;
                    if (s.kind == "jsonl_text") {
                        string t;
                        if (!v74_json_string_field(line, "text", t)) continue;
                        add_entry(t, s.kind, used, quota);
                    } else {
                        string task, p, r;
                        v74_json_string_field(line, "task", task);
                        string tl = v74_lower_ascii(task);
                        if (tl.find("canonical_self") != string::npos ||
                            tl.find("dialogue") != string::npos ||
                            tl.find("dialog") != string::npos) continue;
                        if (!v74_json_string_field(line, "prompt", p)) p.clear();
                        if (!v74_json_string_field(line, "response", r)) continue;
                        string joined = p.empty() ? r : (p + "\n" + r);
                        add_entry(joined, s.kind, used, quota);
                    }
                }
            } else if (s.kind == "csv_empathetic") {
                string text = v74_decode_text(raw, s.enc.empty() ? "auto" : s.enc);
                vector<string> fs;
                string cur;
                bool inq = false;
                bool first_row = true;
                size_t row_start = 0;
                size_t skip_pos = skip_f > 0.0 ? (size_t)((double)text.size() * skip_f) : 0;
                auto process_row = [&]() {
                    fs.push_back(cur);
                    cur.clear();
                    if (first_row) { first_row = false; fs.clear(); return; }
                    if (row_start < skip_pos) { fs.clear(); return; }
                    if (fs.size() < 5) { fs.clear(); return; }
                    string sit = v74_trim(fs[1]);
                    string emo = v74_trim(fs[2]);
                    string utt = v74_trim(fs[4]);
                    auto clean_roles = [](string x) {
                        for (const char* tag : {"Customer :", "Customer:", "Agent :", "Agent:"}) {
                            size_t pos;
                            while ((pos = x.find(tag)) != string::npos)
                                x.erase(pos, std::strlen(tag));
                        }
                        return x;
                    };
                    utt = clean_roles(utt);
                    for (size_t p = 0; (p = sit.find("_comma_", p)) != string::npos;)
                        sit.replace(p, 7, ",");
                    for (size_t p = 0; (p = utt.find("_comma_", p)) != string::npos;)
                        utt.replace(p, 7, ",");
                    string joined = sit;
                    if (!emo.empty()) joined += " (" + emo + ")";
                    if (!utt.empty()) joined += "\n" + utt;
                    fs.clear();
                    add_entry(joined, s.kind, used, quota);
                };
                for (size_t i = 0; i <= text.size() && used < quota; ++i) {
                    char c = (i < text.size()) ? text[i] : '\n';
                    if (inq) {
                        if (c == '"') {
                            if (i + 1 < text.size() && text[i + 1] == '"') {
                                cur.push_back('"');
                                ++i;
                            } else inq = false;
                        } else cur.push_back(c);
                    } else if (c == '"') {
                        inq = true;
                    } else if (c == ',') {
                        fs.push_back(cur);
                        cur.clear();
                    } else if (c == '\n') {
                        if (!cur.empty() && cur.back() == '\r') cur.pop_back();
                        process_row();
                        row_start = i + 1;
                    } else if (c != '\r') {
                        cur.push_back(c);
                    }
                }
            } else {
                throw std::runtime_error("v74-curate-corpus: unknown source kind " + s.kind);
            }
            std::cout << "CURATE_SOURCE kind=" << s.kind << " path=" << s.path
                      << " weight=" << s.weight << " skip_frac=" << skip_f
                      << " quota=" << quota << " used=" << used << "\n";
        }
        write_bytes_file(out_train, train_out);
        write_bytes_file(out_val, val_out);
        if (!out_utf16.empty()) write_bytes_file(out_utf16, utf16_out);
        std::cout << "V74_CURATED train_bytes=" << train_bytes
                  << " val_bytes=" << val_bytes
                  << " accepted=" << accepted
                  << " rejected=" << rejected
                  << " duplicates=" << duplicates
                  << " sources=" << srcs.size()
                  << " train=" << out_train
                  << " val=" << out_val;
        if (!out_utf16.empty())
            std::cout << " utf16=" << out_utf16 << " utf16_bytes=" << utf16_out.size();
        std::cout << "\n";
        return 0;
    }
    if (mode == "v74-build-retrieval") {
        string mask_path = args.get("mask-corpus", args.get("corpus", ""));
        if (mask_path.empty())
            throw std::runtime_error("v74-build-retrieval requires --mask-corpus");
        vector<uint8_t> segbytes;
        if (args.has("segments-file")) {
            segbytes = v74_read_file_bytes(args.get("segments-file"));
        } else {
            string rawpath = args.get("raw", "");
            if (rawpath.empty())
                throw std::runtime_error("v74-build-retrieval requires --raw or --segments-file");
            std::ifstream f(rawpath, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("cannot open " + rawpath);
            int64_t sz = (int64_t)f.tellg();
            int64_t off = args.i("offset", 0);
            int64_t len = args.i("length", sz - off);
            if (off < 0 || len <= 0 || off + len > sz)
                throw std::runtime_error("v74-build-retrieval: invalid raw slice");
            f.seekg((std::streamoff)off);
            segbytes.resize((size_t)len);
            f.read((char*)segbytes.data(), (std::streamsize)len);
            if (!f) throw std::runtime_error("read failed for " + rawpath);
        }
        int64_t seglen = args.i("segment-bytes", 2048);
        if (seglen <= 1 || (int64_t)segbytes.size() % seglen != 0)
            throw std::runtime_error("v74-build-retrieval: segment bytes must divide length");
        int N = (int)((int64_t)segbytes.size() / seglen);
        int T = (int)seglen;
        int channels = (int)args.i("channels", 56);
        long long cal_lo = args.i("cal-lo", 17500000);
        long long cal_hi = args.i("cal-hi", 17508192);
        long long holdout = args.i("holdout-bytes", 2000000);
        vector<float> feats;
        v74_build_retrieval_features(segbytes, N, T, mask_path, cal_lo, cal_hi,
                                     holdout, channels, feats);
        string out = args.get("out", "");
        if (out.empty()) throw std::runtime_error("v74-build-retrieval requires --out cache.raw");
        vector<int64_t> bv((size_t)N * T);
        for (size_t i = 0; i < segbytes.size(); ++i) bv[i] = (int64_t)segbytes[i];
        auto bopts = torch::TensorOptions().dtype(torch::kInt64);
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32);
        std::map<string, Tensor> snap;
        snap["bytes"] = torch::from_blob(bv.data(), {N, T}, bopts).clone();
        snap["feats"] = torch::from_blob(feats.data(), {N, T, channels, 8}, fopts).clone();
        snap["channels"] = torch::tensor({(int64_t)channels}, bopts);
        snap["segment_bytes"] = torch::tensor({seglen}, bopts);
        write_raw_file(out, snap);
        std::cout << "V74_RETRIEVAL_BUILT segments=" << N
                  << " seg_len=" << T << " channels=" << channels
                  << " mask_corpus=" << mask_path
                  << " saved=" << out << "\n";
        return 0;
    }
    string ckpt = args.get("checkpoint", "");
    if (ckpt.empty()) throw std::runtime_error("v74 mode requires --checkpoint path.pt|raw");
    auto ck = load_v74_any(ckpt, dev);
    V74Model model(std::move(ck), dev);
    if (args.has("approx-concept"))
        model.approx_concept = args.b("approx-concept", true);
    else if (args.has("no-approx-concept"))
        model.approx_concept = false;
    else
        model.approx_concept = (mode == "v74-train");
    if (args.has("fast-scan") && args.b("fast-scan", true)) {
        model.fast_parallel_scan = true;
        model.fast_scan_iters = (int)std::max<int64_t>(
            1, std::min<int64_t>(16, args.i("fast-scan-iters", 4)));
    }
    if (args.has("fast-fusion") && args.b("fast-fusion", true))
        model.fast_vector_fusion = true;
    if (args.has("bf16") && args.b("bf16", true))
        model.fast_bf16 = true;
    if (args.has("skip-wide") && args.b("skip-wide", true))
        model.skip_temporal_wide = true;
    if (args.has("skip-ultra") && args.b("skip-ultra", true))
        model.skip_temporal_ultra = true;
    if (args.has("skip-long-dilation") && args.b("skip-long-dilation", true))
        model.skip_long_dilation = true;
    if (args.has("skip-long-ctx") && args.b("skip-long-ctx", true))
        model.skip_long_ctx = true;
    if (args.has("inc-gen") && !args.b("inc-gen", true))
        model.incremental_generate = false;
    if (args.has("no-inc-gen") && args.b("no-inc-gen", true))
        model.incremental_generate = false;
    if (args.has("tf32") && args.b("tf32", true)) {
        at::globalContext().setAllowTF32CuBLAS(true);
        at::globalContext().setAllowTF32CuDNN(true);
        at::globalContext().setFloat32MatmulPrecision("high");
    }
    int64_t params = v74_param_count(model.W);
    if (args.has("zero-prefix")) {
        std::stringstream ss(args.get("zero-prefix", ""));
        string tok;
        torch::NoGradGuard ng;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            for (auto& kv : model.W) {
                if (kv.first.rfind(tok, 0) == 0) {
                    auto z = torch::zeros_like(kv.second);
                    kv.second.data().copy_(z);
                }
            }
        }
    }
    if (mode == "v74-enable-superpos-loop") {
        auto& f = model.cfg.fusion;
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-enable-superpos-loop requires --out path.raw");
        if (f.deep_expand_superpos_dim <= 0 ||
            !model.has("fusion.superpos.word_chain_table"))
            throw std::runtime_error("v74-enable-superpos-loop requires superpos module");
        f.deep_expand_superpos_loop = 1;
        if (args.has("read-gate")) {
            float rg = args.f("read-gate", 0.05f);
            if (model.has("fusion.deep_expand_concept.read_gate"))
                model.W.at("fusion.deep_expand_concept.read_gate").fill_(rg);
        }
        if (args.has("reinit-superpos-out")) {
            float sc = args.f("reinit-superpos-out", 0.005f);
            torch::NoGradGuard ng;
            torch::manual_seed(7411);
            for (const char* nm : {"bit_head", "context", "hier", "chain_head"}) {
                string wk = string("fusion.superpos.") + nm + ".weight";
                string bk = string("fusion.superpos.") + nm + ".bias";
                if (model.has(wk)) {
                    auto w = model.W.at(wk);
                    model.W[wk] = (torch::randn(w.sizes(),
                        torch::TensorOptions().dtype(torch::kFloat32).device(dev)) * sc);
                }
                if (model.has(bk)) model.W.at(bk).fill_(0.0f);
            }
        }
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SUPERPOS_LOOP_ENABLED dim=" << f.deep_expand_superpos_dim
                  << " params=" << v74_param_count(model.W)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-upgrade-superpos-readout") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-upgrade-superpos-readout requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_superpos_dim != 64 ||
            !model.has("fusion.superpos.word_chain_table"))
            throw std::runtime_error("v74-upgrade-superpos-readout requires superpos_dim=64");
        if (model.has("fusion.superpos.read_conf.weight"))
            throw std::runtime_error("v74-upgrade-superpos-readout: already upgraded");
        int64_t erased = 0;
        for (const char* nm : {
                "fusion.superpos.bit_head.weight", "fusion.superpos.bit_head.bias",
                "fusion.superpos.chain_head.weight", "fusion.superpos.chain_head.bias",
                "fusion.superpos.context.weight", "fusion.superpos.context.bias",
                "fusion.superpos.hier.weight", "fusion.superpos.hier.bias",
                "definition_lexicon.query_proj.weight"}) {
            auto it = model.W.find(nm);
            if (it != model.W.end()) { erased += it->second.numel(); model.W.erase(it); }
        }
        if (erased <= 0)
            throw std::runtime_error("v74-upgrade-superpos-readout: no old readout tensors found");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7412);
        auto mk = [&](const string& n, vector<int64_t> sh, float scale, bool zero) {
            Tensor x = zero ? torch::zeros(sh, fopts)
                            : (torch::randn(sh, fopts) * scale);
            model.W[n] = x;
        };
        int64_t dh = f.deep_hid, hd = f.hid;
        const string p = "fusion.superpos.";
        int64_t Rdim = 256, Dctx = 96, Dhier = 48;
        mk(p + "read_conf.weight", {1, Rdim}, 0.01f, false);
        mk(p + "read_conf.bias", {1}, 0.0f, true);
        model.W[p + "read_conf.bias"].fill_(-1.0f);
        mk(p + "bit_head.weight", {8, Rdim}, 0.01f, false);
        mk(p + "bit_head.bias", {8}, 0.0f, true);
        mk(p + "bit_gate", {8}, 0.0f, true);
        model.W[p + "bit_gate"].fill_(0.05f);
        mk(p + "aux_head.weight", {32, Rdim}, 0.01f, false);
        mk(p + "aux_head.bias", {32}, 0.0f, true);
        mk(p + "aux_gate", {32}, 0.0f, true);
        model.W[p + "aux_gate"].fill_(0.05f);
        mk(p + "context1.weight", {Dctx, Rdim}, 0.01f, false);
        mk(p + "context1.bias", {Dctx}, 0.0f, true);
        mk(p + "context2.weight", {dh, Dctx}, 0.005f, false);
        mk(p + "context2.bias", {dh}, 0.0f, true);
        mk(p + "context_norm.weight", {dh}, 0.0f, true);
        model.W[p + "context_norm.weight"].fill_(1.0f);
        mk(p + "context_norm.bias", {dh}, 0.0f, true);
        mk(p + "context_gate", {dh}, 0.0f, true);
        model.W[p + "context_gate"].fill_(0.0f);
        mk(p + "hier1.weight", {Dhier, Rdim}, 0.01f, false);
        mk(p + "hier1.bias", {Dhier}, 0.0f, true);
        mk(p + "hier2.weight", {hd, Dhier}, 0.01f, false);
        mk(p + "hier2.bias", {hd}, 0.0f, true);
        mk(p + "hier_norm.weight", {hd}, 0.0f, true);
        model.W[p + "hier_norm.weight"].fill_(1.0f);
        mk(p + "hier_norm.bias", {hd}, 0.0f, true);
        mk(p + "hier_gate", {hd}, 0.0f, true);
        model.W[p + "hier_gate"].fill_(0.0f);
        int64_t new_params = v74_param_count(model.W);
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-upgrade-superpos-readout would exceed 500M parameters");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SUPERPOS_READOUT_UPGRADED erased=" << erased
                  << " rdim=" << Rdim << " ctx_latent=" << Dctx
                  << " hier_latent=" << Dhier
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-refine-readout") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-refine-readout requires --out path.raw");
        if (!model.has("fusion.superpos.read_conf.weight"))
            throw std::runtime_error("v74-refine-readout requires upgraded superpos readout");
        if (model.has("fusion.superpos.context_gate"))
            model.W.at("fusion.superpos.context_gate").fill_(0.0f);
        if (model.has("fusion.superpos.hier_gate"))
            model.W.at("fusion.superpos.hier_gate").fill_(0.0f);
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SUPERPOS_READOUT_REFINED context_gate=0 hier_gate=0 params="
                  << v74_param_count(model.W) << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-monitor-loop") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-monitor-loop requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (!model.has("fusion.superpos.read_conf.weight"))
            throw std::runtime_error("v74-add-monitor-loop requires upgraded superpos readout");
        if (model.has("fusion.monitor.in.weight"))
            throw std::runtime_error("v74-add-monitor-loop: checkpoint already has monitor");
        if (!model.has("definition_lexicon.member_keys"))
            throw std::runtime_error("v74-add-monitor-loop requires concept field member_keys");
        int64_t erased = 0;
        for (auto it = model.W.begin(); it != model.W.end();) {
            if (it->first.rfind("definition_lexicon.", 0) == 0 &&
                it->first != "definition_lexicon.member_keys") {
                erased += it->second.numel();
                it = model.W.erase(it);
            } else ++it;
        }
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7413);
        auto mk = [&](const string& n, vector<int64_t> sh, float scale, bool zero) {
            Tensor x = zero ? torch::zeros(sh, fopts)
                            : (torch::randn(sh, fopts) * scale);
            model.W[n] = x;
        };
        int Dm = 24;
        const string p = "fusion.monitor.";
        mk(p + "in.weight", {Dm, 32 + 8}, 0.01f, false);
        mk(p + "in.bias", {Dm}, 0.0f, true);
        mk(p + "gate_x.weight", {Dm, Dm}, 0.02f, false);
        mk(p + "gate_x.bias", {Dm}, 0.0f, true);
        mk(p + "gate_h.weight", {Dm, Dm}, 0.02f, false);
        mk(p + "rec_x.weight", {Dm, Dm}, 0.02f, false);
        mk(p + "rec_x.bias", {Dm}, 0.0f, true);
        mk(p + "rec_h.weight", {Dm, Dm}, 0.02f, false);
        mk(p + "lane", {V74_THOUGHT_HORIZONS, Dm}, 0.01f, false);
        mk(p + "lane_gate_bias", {V74_THOUGHT_HORIZONS}, 0.0f, true);
        model.W.at(p + "lane_gate_bias").copy_(
            torch::tensor({-2.8f, -2.5f, -2.2f, -1.9f}, fopts));
        mk(p + "out.weight", {8, V74_THOUGHT_HORIZONS * Dm}, 0.005f, false);
        mk(p + "out.bias", {8}, 0.0f, true);
        mk(p + "conf.weight", {1, V74_THOUGHT_HORIZONS * Dm}, 0.0f, true);
        mk(p + "conf.bias", {1}, 0.0f, true);
        model.W.at(p + "conf.bias").fill_(1.0f);
        // Internal reason channel + templated lane head live in the unused
        // tail of member_keys (already counted parameters; untouched by field).
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        int64_t Dr = 32, dh = f.deep_hid, h = f.hid;
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        int64_t tail_n = base.numel() - field_used;
        if (tail_n < Dr * 96 + 32 + dh * Dr + h * Dr + 8 * Dr + 8 * Dm + 8)
            throw std::runtime_error("v74-add-monitor-loop: member_keys tail too small");
        base.narrow(0, field_used, tail_n).zero_();
        auto put_tail = [&](int64_t off, const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + off, n).copy_(data.reshape({-1}).to(dev));
        };
        int64_t off = 0;
        put_tail(off, torch::randn({Dr, 96}, fopts) * 0.01f); off += Dr * 96;
        put_tail(off, torch::zeros({Dr}, fopts)); off += Dr;
        put_tail(off, torch::randn({dh, Dr}, fopts) * 0.005f); off += dh * Dr;
        put_tail(off, torch::randn({h, Dr}, fopts) * 0.005f); off += h * Dr;
        put_tail(off, torch::randn({8, Dr}, fopts) * 0.005f); off += 8 * Dr;
        put_tail(off, torch::randn({8, Dm}, fopts) * 0.01f); off += 8 * Dm;
        put_tail(off, torch::zeros({8}, fopts)); off += 8;
        int64_t new_params = v74_param_count(model.W);
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-add-monitor-loop would exceed 500M parameters");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_MONITOR_ADDED dm=" << Dm << " erased_lex=" << erased
                  << " tail_used=" << off << " reason_dim=32"
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-meta-monitor") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-meta-monitor requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (!model.has("fusion.monitor.in.weight"))
            throw std::runtime_error("v74-add-meta-monitor requires monitor loop");
        if (f.deep_expand_meta_monitor != 0)
            throw std::runtime_error("v74-add-meta-monitor: already enabled");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7414);
        int Dm = 24, Dg = 32, bf_dim = 32;
        int64_t dh = f.deep_hid, h = f.hid;
        int64_t off_meta = 32 * 96 + 32 + dh * 32 + h * 32 + 8 * 32 +
                           8 * Dm + 8;
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        int64_t need = off_meta + 9129;
        if (field_used + need > base.numel())
            throw std::runtime_error("v74-add-meta-monitor: member_keys tail too small");
        int64_t mo = off_meta;
        auto put = [&](const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + mo, n).copy_(data.reshape({-1}).to(dev));
            mo += n;
        };
        auto W = [&](vector<int64_t> sh, float std) {
            put(torch::randn(sh, fopts) * std);
        };
        auto Z = [&](vector<int64_t> sh) { put(torch::zeros(sh, fopts)); };
        W({Dg, Dm + bf_dim}, 0.01f);          // Wmi
        Z({Dg});                              // bmi
        W({Dg, Dg}, 0.02f);                   // Wmgx
        W({Dg, Dg}, 0.02f);                   // Wmgh
        put(torch::full({Dg}, -2.5f, fopts)); // bmg
        W({Dg, Dg}, 0.02f);                   // Wmrx
        W({Dg, Dg}, 0.02f);                   // Wmrh
        Z({Dg});                              // bmr
        W({Dm, Dg}, 0.01f);                   // Wm2l
        W({8, Dg}, 0.005f);                   // Wmo
        Z({8});                               // bmo
        Z({1, Dg});                           // Wmc
        Z({1});                               // bmc
        W({Dg, Dg}, 0.01f);                   // Wmr_g
        W({Dg, Dg}, 0.01f);                   // Wmaux
        Z({Dg});                              // bmaux
        if (mo - off_meta != 9129)
            throw std::runtime_error("v74-add-meta-monitor internal tail layout mismatch");
        f.deep_expand_meta_monitor = 1;
        int64_t new_params = v74_param_count(model.W);
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-add-meta-monitor exceeds 500M params");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_META_MONITOR_ADDED dg=" << Dg
                  << " tail_off=" << off_meta << " tail_added=" << (mo - off_meta)
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-reason-gates") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-reason-gates requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_reason_gate != 0)
            throw std::runtime_error("v74-add-reason-gates: already enabled");
        if (f.deep_expand_meta_monitor == 0)
            throw std::runtime_error("v74-add-reason-gates requires meta monitor");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        int64_t gate_off = 32 * 96 + 32 + (int64_t)f.deep_hid * 32 +
                           (int64_t)f.hid * 32 + 8 * 32 + 8 * 24 + 8 + 9129;
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        if (field_used + gate_off + 3 > base.numel())
            throw std::runtime_error("v74-add-reason-gates: tail too small");
        base.narrow(0, field_used + gate_off, 3).copy_(torch::zeros({3}, fopts));
        f.deep_expand_reason_gate = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_REASON_GATES_ADDED gate_off=" << gate_off
                  << " init=0 params=" << v74_param_count(model.W)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-freeform-self") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-freeform-self requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_freeform_self != 0)
            throw std::runtime_error("v74-add-freeform-self: already enabled");
        if (f.deep_expand_meta_monitor == 0 || f.deep_expand_reason_gate == 0)
            throw std::runtime_error("v74-add-freeform-self requires meta monitor + reason gates");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7415);
        int64_t Dm = 24;
        int64_t fo = 32 * 96 + 32 + (int64_t)f.deep_hid * 32 +
                     (int64_t)f.hid * 32 + 8 * 32 + 8 * Dm + 8 + 9129 + 3;
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        int64_t need = fo + 5633;
        if (field_used + need > base.numel())
            throw std::runtime_error("v74-add-freeform-self: member_keys tail too small");
        int64_t mo = fo;
        auto put = [&](const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + mo, n).copy_(data.reshape({-1}).to(dev));
            mo += n;
        };
        auto W = [&](vector<int64_t> sh, float std) { put(torch::randn(sh, fopts) * std); };
        auto Z = [&](vector<int64_t> sh) { put(torch::zeros(sh, fopts)); };
        W({Dm, 8}, 0.01f);      // Wp
        W({Dm, 32}, 0.01f);     // Wr0
        Z({Dm});                // br0
        W({Dm, Dm}, 0.02f);     // Wq
        W({Dm, Dm}, 0.02f);     // Wk
        W({Dm, Dm}, 0.02f);     // Wv
        W({Dm, Dm}, 0.02f);     // Wrr
        W({Dm, Dm}, 0.02f);     // Wru
        W({Dm, Dm}, 0.02f);     // Wur
        W({8, Dm}, 0.01f);      // Wfaux
        Z({8});                  // bfaux
        W({8, Dm}, 0.005f);     // Wfbit
        Z({8});                  // bfbit
        Z({1, Dm});              // Wfconf
        Z({1});                  // bfconf
        W({32, Dm}, 0.01f);     // Wfr
        if (mo - fo != 5633)
            throw std::runtime_error("v74-add-freeform-self tail layout mismatch");
        f.deep_expand_freeform_self = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_FREEFORM_SELF_ADDED tail_off=" << fo
                  << " tail_added=" << (mo - fo)
                  << " params=" << v74_param_count(model.W)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-logic-templates") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-logic-templates requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_logic_templates != 0)
            throw std::runtime_error("v74-add-logic-templates: already enabled");
        if (f.deep_expand_freeform_self == 0)
            throw std::runtime_error("v74-add-logic-templates requires freeform self");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7416);
        int64_t Dm = 24;
        int64_t toff = 32 * 96 + 32 + (int64_t)f.deep_hid * 32 +
                       (int64_t)f.hid * 32 + 8 * 32 + 8 * Dm + 8 + 9129 +
                       3 + 5633;
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        int64_t need = toff + 405;
        if (field_used + need > base.numel())
            throw std::runtime_error("v74-add-logic-templates: tail too small");
        int64_t mo = toff;
        auto put = [&](const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + mo, n).copy_(data.reshape({-1}).to(dev));
            mo += n;
        };
        put(torch::randn({5, Dm}, fopts) * 0.02f);  // Wctrl
        put(torch::randn({5, Dm}, fopts) * 0.02f);  // Wcu
        put(torch::zeros({5}, fopts));              // bctrl
        put(torch::randn({32, 5}, fopts) * 0.01f);  // Wpi
        f.deep_expand_logic_templates = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_LOGIC_TEMPLATES_ADDED templates=5 tail_off=" << toff
                  << " tail_added=" << (mo - toff)
                  << " params=" << v74_param_count(model.W)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-sdft-bridge") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-sdft-bridge requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_sdft_bridge != 0)
            throw std::runtime_error("v74-add-sdft-bridge: already enabled");
        if (f.deep_expand_logic_templates == 0)
            throw std::runtime_error("v74-add-sdft-bridge requires logic templates");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        int64_t Dm = 24;
        int64_t boff = 32 * 96 + 32 + (int64_t)f.deep_hid * 32 +
                       (int64_t)f.hid * 32 + 8 * 32 + 8 * Dm + 8 + 9129 +
                       3 + 5633 + 405;
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        if (field_used + boff + 128 > base.numel())
            throw std::runtime_error("v74-add-sdft-bridge: member_keys tail too small");
        // Self-distillation bridge: per-channel gates for aligning the
        // student's internal horizon superposition aux (32), thought workspace
        // (64) and self-hearing reason channel (32) to the demonstration-
        // conditioned teacher. Sigmoid(logit(-2.944)) = 0.05 initial gate.
        base.narrow(0, field_used + boff, 128)
            .copy_(torch::full({128}, -2.944439f, fopts));
        f.deep_expand_sdft_bridge = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SDFT_BRIDGE_ADDED gates=128 tail_off=" << boff
                  << " params=" << v74_param_count(model.W)
                  << " headroom=" << (500000000LL - v74_param_count(model.W))
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-icl-bridge") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-icl-bridge requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_icl_bridge != 0)
            throw std::runtime_error("v74-add-icl-bridge: already enabled");
        if (f.deep_expand_sdft_bridge == 0)
            throw std::runtime_error("v74-add-icl-bridge requires SDFT bridge");
        if (f.deep_expand_logic_templates == 0 || f.deep_expand_freeform_self == 0)
            throw std::runtime_error("v74-add-icl-bridge requires freeform self + logic templates");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7417);
        int64_t h = (int64_t)f.hid;
        int64_t off = v74_icl_bridge_offset(model.cfg);
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        int64_t total = v74_icl_total_tail_size(model.cfg);
        if (field_used + off + total > base.numel())
            throw std::runtime_error("v74-add-icl-bridge: member_keys tail too small");
        int64_t mo = off;
        auto put = [&](const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + mo, n).copy_(data.reshape({-1}).to(dev));
            mo += n;
        };
        auto W = [&](vector<int64_t> sh, float std) {
            put(torch::randn(sh, fopts) * std);
        };
        auto Z = [&](vector<int64_t> sh) { put(torch::zeros(sh, fopts)); };
        // ICL context adapter (4*32*h + 2).
        W({32, h}, 0.02f);           // Wq
        W({32, h}, 0.02f);           // Wk
        W({32, h}, 0.02f);           // Wv
        Z({h, 32});                  // Wo zero-init residual
        put(torch::full({1}, -2.0f, fopts)); // context gate
        put(torch::zeros({1}, fopts));       // pair-retrieval mix (sigmoid 0.5)
        // Per-system SDFT bridge projections.
        put(torch::eye(32, fopts)); Z({32});       // aux
        put(torch::eye(64, fopts)); Z({64});       // thought state
        put(torch::eye(32, fopts)); Z({32});       // reason
        put(torch::eye(96, fopts)); Z({96});       // monitor lanes
        put(torch::eye(32, fopts)); Z({32});       // meta state G
        put(torch::eye(7, fopts));  Z({7});        // template posterior pi (7)
        // Extra two logic templates: ANALOGY and COPY-DEMO.
        W({2, 24}, 0.02f);           // Wctrl2
        W({2, 24}, 0.02f);           // Wcu2
        Z({2});                      // bctrl2
        W({32, 2}, 0.01f);           // Wpi2
        if (mo - off != total)
            throw std::runtime_error("v74-add-icl-bridge internal tail layout mismatch");
        f.deep_expand_icl_bridge = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_ICL_BRIDGE_ADDED tail_off=" << off
                  << " adapter_scalars=" << v74_icl_adapter_size(model.cfg)
                  << " bridge_proj_scalars=" << v74_icl_bridge_projections_size()
                  << " extra_templates=2 total_tail=" << total
                  << " params=" << v74_param_count(model.W)
                  << " headroom=" << (500000000LL - v74_param_count(model.W))
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-multilevel-parse") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-multilevel-parse requires --out path.raw");
        auto& f = model.cfg.fusion;
        if (f.deep_expand_multilevel_parse != 0)
            throw std::runtime_error("v74-add-multilevel-parse: already enabled");
        if (f.deep_expand_icl_bridge == 0)
            throw std::runtime_error("v74-add-multilevel-parse requires ICL bridge");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7418);
        int64_t h = (int64_t)f.hid;
        int64_t off = v74_parse_tail_offset(model.cfg);
        int64_t total = v74_parse_tail_size(model.cfg);
        int64_t N = f.concept_field_units, K = f.concept_field_dim;
        int64_t field_used = N * (3 * K + 24);
        auto base = model.W.at("definition_lexicon.member_keys").reshape({-1});
        if (field_used + off + total > base.numel())
            throw std::runtime_error("v74-add-multilevel-parse: member_keys tail too small");
        int64_t mo = off;
        auto put = [&](const Tensor& data) {
            int64_t n = data.numel();
            base.narrow(0, field_used + mo, n).copy_(data.reshape({-1}).to(dev));
            mo += n;
        };
        put(torch::randn({32, 193}, fopts) * 0.02f);  // W_parse
        put(torch::zeros({32}, fopts));               // b_parse
        put(torch::zeros({h, 32}, fopts));            // W_parse_u zero-init
        put(torch::full({1}, -2.0f, fopts));          // parse gate
        if (mo - off != total)
            throw std::runtime_error("v74-add-multilevel-parse internal tail mismatch");
        f.deep_expand_multilevel_parse = 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_MULTILEVEL_PARSE_ADDED tail_off=" << off
                  << " parse_scalars=" << total
                  << " levels=sentence/phrase/word/novelty"
                  << " params=" << v74_param_count(model.W)
                  << " headroom=" << (500000000LL - v74_param_count(model.W))
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-norms") {
        string pref = args.get("prefix", "fusion.");
        for (auto& kv : model.W) {
            if (kv.first.rfind(pref, 0) != 0) continue;
            auto x = kv.second.detach().to(torch::kCPU, torch::kFloat32).contiguous();
            int64_t n = x.numel();
            auto flat = x.reshape({-1});
            if (n == 0) continue;
            double sum = flat.sum().item<double>();
            double mx = flat.abs().max().item<double>();
            double n2 = (flat * flat).sum().item<double>();
            std::cout << "V74_NORM " << kv.first << " n=" << n
                      << " mean=" << (sum / (double)n)
                      << " absmax=" << mx
                      << " rms=" << std::sqrt(n2 / (double)n) << "\n";
        }
        return 0;
    }
    if (mode == "v74-inspect") {
        const char* kind = model.opt.count("__opt_step") ? "resumed" : "fresh";
        int64_t concept_used = model.concept_field_used();
        std::cout << "V74_LOADED format=sscf-bitfirst-unified-v5 tensors="
                  << model.W.size() << " tensor_numel=" << model.declared_params
                  << " params=" << params
                  << " core_layers=" << model.cfg.core.n_layers
                  << " long_layers=" << model.cfg.lb.n_layers
                  << " retrieval_channels=" << model.cfg.n_retrieval_channels
                  << " dm1_slots=" << model.cfg.dm1.slots
                  << " dm2_slots=" << model.cfg.dm2.slots
                  << " lex_concepts=" << model.cfg.lex.concepts
                  << " expand_blocks=" << model.cfg.fusion.deep_expand_blocks
                  << " thought_dim=" << model.cfg.fusion.deep_expand_thought_dim
                  << " superpos_dim=" << model.cfg.fusion.deep_expand_superpos_dim
                  << " superpos_loop=" << model.cfg.fusion.deep_expand_superpos_loop
                  << " meta_monitor=" << model.cfg.fusion.deep_expand_meta_monitor
                  << " reason_gate=" << model.cfg.fusion.deep_expand_reason_gate
                  << " freeform_self=" << model.cfg.fusion.deep_expand_freeform_self
                  << " logic_templates=" << model.cfg.fusion.deep_expand_logic_templates
                  << " sdft_bridge=" << model.cfg.fusion.deep_expand_sdft_bridge
                  << " icl_bridge=" << model.cfg.fusion.deep_expand_icl_bridge
                  << " multilevel_parse=" << model.cfg.fusion.deep_expand_multilevel_parse
                  << " concept_units=" << model.cfg.fusion.concept_field_units
                  << " concept_dim=" << model.cfg.fusion.concept_field_dim
                  << " concept_param_backed=" << model.cfg.fusion.concept_field_param_backed
                  << " concept_used=" << concept_used
                  << " opt_state=" << kind << "\n";
        for (auto& kv : model.W) {
            std::cout << kv.first << " shape=" << kv.second.sizes() << "\n";
        }
        return 0;
    }
    if (mode == "v74-strip-opt") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-strip-opt requires --out path.raw");
        size_t nopt = model.opt.size();
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_STRIP_OPT removed_keys=" << nopt
                  << " params=" << params
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-convert") {
        string out = args.get("out", "");
        if (out.empty()) throw std::runtime_error("v74-convert requires --out path.raw");
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_CONVERTED params=" << params
                  << " tensor_numel=" << model.declared_params
                  << " expand_blocks=" << model.cfg.fusion.deep_expand_blocks
                  << " saved=" << out << " cap=500000000\n";
        return 0;
    }
    if (mode == "v74-consolidate") {
        string sessions = args.get("sessions", "");
        string out = args.get("out", "");
        if (sessions.empty() || out.empty())
            throw std::runtime_error("v74-consolidate requires --sessions and --out");
        string merge_mode = args.get("merge-mode", "avg");
        if (merge_mode != "avg" && merge_mode != "sum")
            throw std::runtime_error("v74-consolidate: --merge-mode must be avg|sum");
        vector<std::pair<string, double>> specs;
        double total_w = 0.0;
        {
            std::stringstream ss(sessions);
            string tok;
            while (std::getline(ss, tok, ';')) {
                tok = v74_trim(tok);
                if (tok.empty()) continue;
                string path = tok;
                double w = 1.0;
                auto colon = tok.rfind(':');
                if (colon != string::npos && colon + 1 < tok.size()) {
                    try {
                        size_t ep = 0;
                        double v = std::stod(tok.substr(colon + 1), &ep);
                        if (ep == tok.size() - colon - 1) { path = tok.substr(0, colon); w = v; }
                    } catch (...) {}
                }
                if (w <= 0.0) throw std::runtime_error("v74-consolidate: session weight must be >0");
                specs.push_back({path, w});
                total_w += w;
            }
        }
        if (specs.empty()) throw std::runtime_error("v74-consolidate: no sessions");
        auto base_cfg_bits = encode_v74_cfg(model.cfg);
        std::map<string, Tensor> delta;
        Tensor uv;
        if (model.has("fusion.deep_expand_hier.unit_valid"))
            uv = model.W.at("fusion.deep_expand_hier.unit_valid").to(torch::kFloat32);
        int64_t merged_params = 0;
        for (auto& sp : specs) {
            auto sck = load_v74_any(sp.first, dev);
            if (encode_v74_cfg(sck.cfg) != base_cfg_bits)
                throw std::runtime_error("v74-consolidate: config mismatch for " + sp.first);
            for (auto& kv : model.W) {
                const string& k = kv.first;
                if (!v74_is_expand_key(k) || v74_is_buffer_key(k)) continue;
                auto it = sck.W.find(k);
                if (it == sck.W.end() || it->second.sizes() != kv.second.sizes())
                    throw std::runtime_error("v74-consolidate: shape/key mismatch " + k);
                Tensor d = (it->second.to(torch::kFloat32) -
                            kv.second.to(torch::kFloat32)) * (float)sp.second;
                auto dit = delta.find(k);
                if (dit == delta.end()) delta[k] = d;
                else dit->second = dit->second + d;
                merged_params += kv.second.numel();
            }
            auto uit = sck.W.find("fusion.deep_expand_hier.unit_valid");
            if (uit != sck.W.end()) {
                Tensor su = uit->second.to(torch::kFloat32);
                uv = uv.defined() ? torch::maximum(uv, su) : su;
            }
        }
        float scale = (merge_mode == "avg") ? (float)(1.0 / total_w) : 1.0f;
        int64_t nkeys = 0;
        for (auto& kv : delta) {
            Tensor base = model.W.at(kv.first).to(torch::kFloat32);
            model.W[kv.first] = (base + kv.second * scale).contiguous();
            ++nkeys;
        }
        if (uv.defined())
            model.W["fusion.deep_expand_hier.unit_valid"] =
                (uv > 0).to(torch::kFloat32).to(dev);
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_CONSOLIDATED sessions=" << specs.size()
                  << " mode=" << merge_mode
                  << " merged_keys=" << nkeys
                  << " merged_param_touches=" << merged_params
                  << " params=" << v74_param_count(model.W)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-concept-field") {
        auto& f = model.cfg.fusion;
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-concept-field requires --out path.raw");
        if (f.concept_field_units > 0 || model.has("fusion.concept_field.word_keys"))
            throw std::runtime_error("v74-add-concept-field: checkpoint already has a concept field");
        int64_t N = args.i("units", 262144);
        int64_t K = args.i("dim", 32);
        if (N <= 0 || N > 2097152 || K <= 0 || K > 256)
            throw std::runtime_error("v74-add-concept-field: invalid units/dim");
        int64_t h = f.hid;
        if (h <= 0) throw std::runtime_error("v74-add-concept-field: invalid fusion hidden dim");
        int64_t cost = v74_expand_concept_read_cost(K, h);
        if (params + cost > 500000000LL)
            throw std::runtime_error("v74-add-concept-field would exceed 500M parameter budget");
        int64_t seed = args.i("seed", 7409);
        torch::manual_seed(seed);
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        const string p = "fusion.deep_expand_concept";
        auto rnd = [&](int64_t rows, int64_t cols, float scale) {
            return (torch::randn({rows, cols}, opts) * scale).to(dev);
        };
        float sh = 1.0f / std::sqrt((float)h);
        float sk = 1.0f / std::sqrt((float)K);
        model.W[p + ".q_proj.weight"] = rnd(K, h, sh);
        model.W[p + ".q_proj.bias"] = torch::zeros({K}, opts).to(dev);
        model.W[p + ".wd.weight"] = rnd(K, K, sk);
        model.W[p + ".wd.bias"] = torch::zeros({K}, opts).to(dev);
        model.W[p + ".dm.weight"] = rnd(K, K, sk);
        model.W[p + ".dm.bias"] = torch::zeros({K}, opts).to(dev);
        model.W[p + ".read_gate"] = torch::zeros({8}, opts).to(dev);
        model.W[p + ".log_temps"] = torch::zeros({3}, opts).to(dev);
        model.W[p + ".layer_mix"] = torch::zeros({3}, opts).to(dev);
        const string cp = "fusion.concept_field";
        model.W[cp + ".word_keys"] = torch::zeros({N, K}, opts).to(dev);
        model.W[cp + ".def_keys"] = torch::zeros({N, K}, opts).to(dev);
        model.W[cp + ".meta_keys"] = torch::zeros({N, K}, opts).to(dev);
        model.W[cp + ".word_values"] = torch::zeros({N, 8}, opts).to(dev);
        model.W[cp + ".def_values"] = torch::zeros({N, 8}, opts).to(dev);
        model.W[cp + ".meta_values"] = torch::zeros({N, 8}, opts).to(dev);
        model.W[cp + ".unit_valid"] = torch::zeros({N}, opts).to(dev);
        model.W[cp + ".write_cursor"] = torch::zeros({1}, opts).to(dev);
        f.concept_field_units = (int)N;
        f.concept_field_dim = (int)K;
        int64_t new_params = v74_param_count(model.W);
        if (new_params != params + cost)
            throw std::runtime_error("v74-add-concept-field parameter accounting mismatch");
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-add-concept-field would exceed 500M parameter budget");
        int64_t mem_scalars = 3 * N * K + 3 * N * 8 + N + 1;
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_CONCEPT_FIELD_ADDED units=" << N
                  << " dim=" << K
                  << " param_cost=" << cost
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " memory_scalars=" << mem_scalars
                  << " memory_mb=" << (double)mem_scalars * 4.0 / (1024.0 * 1024.0)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-superpos") {
        auto& f = model.cfg.fusion;
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-add-superpos requires --out path.raw");
        if (f.deep_expand_superpos_dim > 0 ||
            model.has("fusion.superpos.word_chain_table"))
            throw std::runtime_error("v74-add-superpos: checkpoint already has superposition module");
        if (!model.concept_param_backed())
            throw std::runtime_error("v74-add-superpos requires param-backed concept checkpoint");
        if (f.deep_expand_thought_dim != 64 || f.deep_hid <= 0 || f.hid <= 0)
            throw std::runtime_error("v74-add-superpos expects thought_dim=64, deep_hid>0, hid>0");
        int64_t erased = 0;
        for (const char* nm : {"definition_lexicon.concept_keys",
                               "definition_lexicon.member_valid",
                               "definition_lexicon.member_targets"}) {
            auto it = model.W.find(nm);
            if (it != model.W.end()) {
                erased += it->second.numel();
                model.W.erase(it);
            }
        }
        if (erased <= 0)
            throw std::runtime_error("v74-add-superpos: no old lexicon tensors to repurpose");
        torch::NoGradGuard ng;
        auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        torch::manual_seed(7410);
        auto mk = [&](const string& n, vector<int64_t> sh, float scale, bool zero) {
            Tensor x = zero ? torch::zeros(sh, fopts)
                            : (torch::randn(sh, fopts) * scale);
            model.W[n] = x;
        };
        int64_t Ds = 64, h = f.hid, dh = f.deep_hid, hd = f.hid;
        int64_t Dtab = 16;
        const string p = "fusion.superpos.";
        auto mkw = [&](const string& n, vector<int64_t> sh, bool zero = false) {
            mk(p + n + ".weight", sh, 0.02f, zero);
        };
        auto mkb = [&](const string& n, vector<int64_t> sh) {
            mk(p + n + ".bias", sh, 0.0f, true);
        };
        mkw("slot_u", {Ds, h});
        mkw("slot_bit", {Ds, V74_BIT_FEAT_DIM});
        mkw("slot_hex", {Ds, V74_HEX_FEAT_DIM});
        mkw("slot_byte", {Ds, V74_BYTE_FEAT_DIM});
        mkw("slot_bits", {Ds, 8});
        mkw("slot_thought", {Ds, 64});
        mkw("slot_table", {Ds, Dtab});
        mk(p + "slot_horizon", {V74_THOUGHT_HORIZONS, Ds}, 0.02f, false);
        mk(p + "slot_bias", {V74_THOUGHT_HORIZONS, Ds}, 0.0f, true);
        mkw("gate_x", {Ds, Ds});
        mkw("gate_h", {Ds, Ds});
        mk(p + "gate_bias", {V74_THOUGHT_HORIZONS, Ds}, 0.0f, true);
        mkw("rec_x", {Ds, Ds});
        mkw("rec_h", {Ds, Ds});
        mk(p + "rec_bias", {V74_THOUGHT_HORIZONS, Ds}, 0.0f, true);
        mkw("str_bits", {Ds, 8});
        mkw("attn_q", {Ds, Ds});
        mkw("attn_k", {Ds, Ds});
        mkw("attn_v", {Ds, Ds});
        mkw("attn_o", {Ds, Ds});
        mkb("attn_o", {Ds});
        mk(p + "attn_pos", {V74_THOUGHT_HORIZONS, V74_THOUGHT_HORIZONS}, 0.0f, true);
        mkw("meta", {Ds, Ds + 32});
        mkb("meta", {Ds});
        mkw("chain", {Ds, Ds + h});
        mkb("chain", {Ds});
        mkw("chain_head", {V74_THOUGHT_AUX_DIM, Ds}, true);
        mkb("chain_head", {V74_THOUGHT_AUX_DIM});
        mkw("bit_first", {32, V74_BIT_FEAT_DIM + Ds});
        mkb("bit_first", {32});
        mkw("hex_ctx", {32, V74_HEX_FEAT_DIM});
        mkb("hex_ctx", {32});
        mkw("byte_ctx", {32, V74_BYTE_FEAT_DIM});
        mkb("byte_ctx", {32});
        mkw("bf_mix", {32, 96});
        mkb("bf_mix", {32});
        mkw("bf_gate", {32, Ds});
        mkb("bf_gate", {32});
        mkw("bit_head", {8, 32}, true);
        mkb("bit_head", {8});
        mkw("context", {dh, 96}, true);
        mkb("context", {dh});
        mkw("hier", {hd, Ds}, true);
        mkb("hier", {hd});
        if (model.has("fusion.deep_expand_concept.read_gate"))
            model.W.at("fusion.deep_expand_concept.read_gate").fill_(0.0f);
        if (model.has("fusion.deep_expand_concept.unk_collapse"))
            model.W.at("fusion.deep_expand_concept.unk_collapse").fill_(0.0f);
        int64_t dense_params = v74_param_count(model.W);
        const int64_t target = 499999968LL;
        int64_t rows = (target - dense_params) / 64;
        if (rows < 1)
            throw std::runtime_error("v74-add-superpos: no parameter room for word-chain table");
        model.W[p + "word_chain_table"] =
            torch::randn({rows, 64}, fopts) * 0.01f;
        f.deep_expand_superpos_dim = (int)Ds;
        int64_t new_params = v74_param_count(model.W);
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-add-superpos would exceed 500M parameters");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SUPERPOS_ADDED dim=" << Ds
                  << " erased_old=" << erased
                  << " dense_params=" << dense_params
                  << " table_rows=" << rows << " table_cols=64"
                  << " table_params=" << rows * 64
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-expand-param-field") {
        auto& f = model.cfg.fusion;
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-expand-param-field requires --out path.raw");
        if (f.concept_field_param_backed)
            throw std::runtime_error("v74-expand-param-field: checkpoint already param-backed");
        if (!model.has("definition_lexicon.member_keys"))
            throw std::runtime_error("v74-expand-param-field: missing definition_lexicon.member_keys");
        int64_t K = f.concept_field_dim > 0 ? f.concept_field_dim : 32;
        if (K != 32)
            throw std::runtime_error("v74-expand-param-field supports dim=32 layout only");
        int64_t rw = 3 * K + 24;
        auto& mk_t = model.W.at("definition_lexicon.member_keys");
        int64_t max_slots = mk_t.numel() / rw;
        int64_t N = args.i("units", 2500000);
        if (N <= 0 || N > max_slots || N < f.concept_field_units)
            throw std::runtime_error("v74-expand-param-field: invalid units for member_keys layout");
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        int64_t used = 0;
        if (!model.has("fusion.concept_field.word_keys") ||
            !model.has("fusion.concept_field.write_cursor"))
            throw std::runtime_error("v74-expand-param-field: no legacy concept field to migrate");
        {
            auto ct = model.W.at("fusion.concept_field.write_cursor")
                          .to(torch::kCPU, torch::kFloat32).contiguous();
            used = (int64_t)std::llround(ct.data_ptr<float>()[0]);
        }
        used = std::max<int64_t>(0, std::min<int64_t>(used, std::min<int64_t>(f.concept_field_units, N)));
        torch::NoGradGuard ng;
        Tensor old_rows;
        if (used > 0) {
            auto wk = model.W.at("fusion.concept_field.word_keys").to(torch::kFloat32).narrow(0, 0, used);
            auto dk = model.W.at("fusion.concept_field.def_keys").to(torch::kFloat32).narrow(0, 0, used);
            auto mk = model.W.at("fusion.concept_field.meta_keys").to(torch::kFloat32).narrow(0, 0, used);
            auto wv = model.W.at("fusion.concept_field.word_values").to(torch::kFloat32).narrow(0, 0, used);
            auto dv = model.W.at("fusion.concept_field.def_values").to(torch::kFloat32).narrow(0, 0, used);
            auto mv = model.W.at("fusion.concept_field.meta_values").to(torch::kFloat32).narrow(0, 0, used);
            old_rows = torch::cat({wk, dk, mk, wv, dv, mv}, 1).contiguous();
        }
        for (auto it = model.W.begin(); it != model.W.end();) {
            if (it->first.rfind("fusion.concept_field.", 0) == 0)
                it = model.W.erase(it);
            else ++it;
        }
        // Semantic placement: LSH field address per word/concept key vector,
        // open-addressed linear probing, compact active slot list.
        vector<float> valid_cpu((size_t)N, 0.0f), active_cpu((size_t)N, 0.0f);
        vector<int64_t> slot_idx((size_t)used, 0);
        if (used > 0) {
            auto old_rows_cpu = old_rows.detach().to(torch::kCPU, torch::kFloat32).contiguous();
            const float* op = old_rows_cpu.data_ptr<float>();
            vector<uint8_t> occ((size_t)N, 0);
            for (int64_t i = 0; i < used; ++i) {
                int64_t slot = v74_concept_semantic_addr(op + (size_t)(i * rw), (int)K, N);
                while (occ[(size_t)slot]) slot = (slot + 1) % N;
                occ[(size_t)slot] = 1;
                slot_idx[(size_t)i] = slot;
                valid_cpu[(size_t)slot] = 1.0f;
                active_cpu[(size_t)i] = (float)slot;
            }
            auto idx_t = torch::from_blob(slot_idx.data(), {used},
                                          torch::TensorOptions().dtype(torch::kLong))
                             .clone().to(dev);
            auto base = mk_t.reshape({-1});
            base.narrow(0, 0, N * rw).view({N, rw})
                .index_copy_(0, idx_t, old_rows.contiguous());
        }
        auto valid = torch::from_blob(valid_cpu.data(), {N}, opts).clone().to(dev);
        auto active_rows = torch::from_blob(active_cpu.data(), {N}, opts).clone().to(dev);
        model.W["fusion.param_field.unit_valid"] = valid;
        model.W["fusion.param_field.active_rows"] = active_rows;
        model.W["fusion.param_field.write_cursor"] =
            torch::full({1}, (float)used, opts).to(dev);
        int64_t added = 0;
        if (!model.has("fusion.deep_expand_concept.unk_collapse")) {
            model.W["fusion.deep_expand_concept.unk_collapse"] =
                torch::zeros({8}, opts).to(dev);
            added += 8;
        }
        if (!model.has("fusion.deep_expand_concept.collapse_gate")) {
            model.W["fusion.deep_expand_concept.collapse_gate"] =
                torch::zeros({V74_THOUGHT_HORIZONS, 8}, opts).to(dev);
            added += V74_THOUGHT_HORIZONS * 8;
        }
        f.concept_field_units = (int)N;
        f.concept_field_dim = (int)K;
        f.concept_field_param_backed = 1;
        int64_t new_params = v74_param_count(model.W);
        if (new_params != params + added)
            throw std::runtime_error("v74-expand-param-field parameter accounting mismatch");
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-expand-param-field would exceed 500M parameters");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        int64_t reused = mk_t.numel();
        std::cout << "V74_PARAM_FIELD_EXPANDED units=" << N
                  << " dim=" << K << " row_width=" << rw
                  << " migrated=" << used << " free=" << (N - used)
                  << " reused_param_scalars=" << reused
                  << " added_params=" << added
                  << " params=" << new_params
                  << " param_field_share=" << (double)reused / (double)new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-add-thought") {
        auto& f = model.cfg.fusion;
        string out = args.get("out", "");
        if (out.empty()) throw std::runtime_error("v74-add-thought requires --out path.raw");
        if (f.deep_expand_thought_dim > 0 ||
            model.has("fusion.deep_expand_thought.in_proj.weight"))
            throw std::runtime_error("v74-add-thought: checkpoint already has thought state");
        int64_t D = args.i("thought-dim", 64);
        if (D <= 0 || D > 512)
            throw std::runtime_error("v74-add-thought: --thought-dim must be 1..512");
        int64_t h = f.hid, H = f.deep_hid;
        if (h <= 0 || H <= 0)
            throw std::runtime_error("v74-add-thought: invalid fusion hidden dims");
        int64_t cost = v74_expand_thought_cost(D, h, H);
        if (params + cost > 500000000LL)
            throw std::runtime_error("v74-add-thought would exceed 500M parameter budget");
        int64_t seed = args.i("seed", 7401);
        torch::manual_seed(seed);
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        const string p = "fusion.deep_expand_thought";
        auto rnd = [&](int64_t rows, int64_t cols, float scale) {
            return (torch::randn({rows, cols}, opts) * scale).to(dev);
        };
        float sd = 1.0f / std::sqrt((float)D);
        float sh = 1.0f / std::sqrt((float)h);
        model.W[p + ".in_proj.weight"] = rnd(D, h, sh);
        model.W[p + ".in_proj.bias"] = torch::zeros({D}, opts).to(dev);
        model.W[p + ".rec_x.weight"] = rnd(D, D, sd);
        model.W[p + ".rec_x.bias"] = torch::zeros({D}, opts).to(dev);
        model.W[p + ".rec_h.weight"] = rnd(D, D, sd);
        model.W[p + ".gate_x.weight"] = rnd(D, D, sd);
        model.W[p + ".gate_x.bias"] = torch::zeros({D}, opts).to(dev);
        model.W[p + ".gate_h.weight"] = rnd(D, D, sd);
        // Zero-init output paths preserve the previous checkpoint's logits exactly.
        model.W[p + ".out_proj.weight"] = torch::zeros({H, D}, opts).to(dev);
        model.W[p + ".out_proj.bias"] = torch::zeros({H}, opts).to(dev);
        model.W[p + ".hier_proj.weight"] = torch::zeros({h, D}, opts).to(dev);
        model.W[p + ".hier_proj.bias"] = torch::zeros({h}, opts).to(dev);
        model.W[p + ".head.weight"] = torch::zeros({8, D}, opts).to(dev);
        model.W[p + ".head.bias"] = torch::zeros({8}, opts).to(dev);
        model.W[p + ".aux_head.weight"] = rnd(V74_THOUGHT_AUX_DIM, D, sd);
        model.W[p + ".aux_head.bias"] =
            torch::zeros({V74_THOUGHT_AUX_DIM}, opts).to(dev);
        f.deep_expand_thought_dim = (int)D;
        int64_t new_params = v74_param_count(model.W);
        if (new_params != params + cost)
            throw std::runtime_error("v74-add-thought parameter accounting mismatch");
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-add-thought would exceed 500M parameter budget");
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_THOUGHT_ADDED dim=" << D
                  << " cost=" << cost
                  << " params=" << new_params
                  << " headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-export-pt") {
        string out = args.get("out", "");
        if (out.empty()) throw std::runtime_error("v74-export-pt requires --out path.pt");
        bool include_opt = args.has("include-opt");
        save_v74_pt(out, model, include_opt);
        std::cout << "V74_EXPORTED_PT params=" << params
                  << " tensor_numel=" << model.declared_params
                  << " expand_blocks=" << model.cfg.fusion.deep_expand_blocks
                  << " expand_arch=" << model.cfg.fusion.deep_expand_arch
                  << " expand_hex=" << model.cfg.fusion.deep_expand_hex
                  << " include_opt=" << (include_opt ? 1 : 0)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-expand") {
        auto& f = model.cfg.fusion;
        int64_t H = f.deep_hid;
        if (H <= 0) throw std::runtime_error("v74-expand requires fusion_deep_hid>0");
        if (params > 500000000LL) throw std::runtime_error("v74 parameter budget exceeded (>500M)");
        int64_t existing = f.deep_expand_blocks;
        string arch = args.get("expand-arch", existing > 0 ? f.deep_expand_arch : "symbiotic");
        if (arch == "swiglu" || arch == "gated_swiglu") arch = "symbiotic";
        if (arch != "gelu" && arch != "symbiotic")
            throw std::runtime_error("v74-expand: --expand-arch must be gelu|symbiotic");
        if (existing > 0 && arch != f.deep_expand_arch)
            throw std::runtime_error("v74-expand: arch mismatch with existing blocks");
        int want_hex = 0;
        if (existing > 0) {
            if (args.has("no-expand-hex") && f.deep_expand_hex)
                throw std::runtime_error("v74-expand: existing blocks use hex encoder");
            if (args.has("expand-hex") && args.b("expand-hex", true) && !f.deep_expand_hex)
                throw std::runtime_error("v74-expand: existing blocks have no hex encoder");
            want_hex = f.deep_expand_hex;
        } else if (args.has("no-expand-hex")) {
            want_hex = 0;
        } else if (args.has("expand-hex")) {
            want_hex = args.b("expand-hex", true) ? 1 : 0;
        } else {
            want_hex = (arch == "symbiotic") ? 1 : 0;
        }
        int64_t block_cost = v74_expand_block_cost(arch, H);
        int64_t out_cost = 8 * H + 8;
        int64_t ana_cost = want_hex ? v74_expand_analytic_cost(H) : 0;
        int64_t hierN = f.deep_expand_hier_units;
        int64_t hierK = f.deep_expand_hier_dim;
        bool add_hier = false;
        bool want_hier = (arch == "symbiotic" && want_hex &&
                          !args.has("no-expand-hier"));
        if (want_hier && !model.has("fusion.deep_expand_hier.word_keys")) {
            if (existing == 0 || args.has("hier-units") || args.has("hier-dim")) {
                hierN = args.i("hier-units", hierN > 0 ? hierN : 4096);
                hierK = args.i("hier-dim", hierK > 0 ? hierK : 32);
                add_hier = true;
            }
        }
        if (add_hier && (hierN <= 0 || hierK <= 0))
            throw std::runtime_error("v74-expand: --hier-units and --hier-dim must be >0");
        int64_t hier_cost = add_hier ? v74_expand_hier_cost(hierN, hierK, f.hid) : 0;
        int64_t first_cost = ((existing == 0) ? out_cost : 0) + ana_cost + hier_cost;
        int64_t max_new = (params + first_cost <= 500000000LL)
                              ? (500000000LL - params - first_cost) / block_cost
                              : 0;
        int64_t blocks = 0;
        if (args.has("expand-blocks")) {
            string s = args.get("expand-blocks", "auto");
            blocks = (s == "auto") ? (existing + max_new) : std::stoll(s);
        } else {
            int64_t cap = (arch == "symbiotic") ? 4 : 6;
            blocks = existing + std::min<int64_t>(max_new, cap);
        }
        if (blocks <= existing)
            throw std::runtime_error("v74-expand requires at least one new block");
        if (blocks - existing > max_new)
            throw std::runtime_error("v74-expand would exceed 500M parameter budget");
        int64_t seed = args.i("seed", 7401);
        torch::manual_seed(seed);
        auto opts = torch::TensorOptions().dtype(torch::kFloat32);
        float stdv = 1.0f / std::sqrt((float)H);
        bool add_out = existing == 0 && !model.has("fusion.deep_expand_out.weight");
        bool add_ana = want_hex && !model.has("fusion.deep_expand_enc_bit.weight");
        if (add_out) {
            model.W["fusion.deep_expand_out.weight"] = torch::zeros({8, H}, opts).to(dev);
            model.W["fusion.deep_expand_out.bias"] = torch::zeros({8}, opts).to(dev);
        }
        if (add_ana) {
            float stda = 1.0f / std::sqrt((float)V74_ANALYTIC_FDIM);
            model.W["fusion.deep_expand_enc_bit.weight"] =
                (torch::randn({H, V74_BIT_FEAT_DIM}, opts) * stda).to(dev);
            model.W["fusion.deep_expand_enc_bit.bias"] = torch::zeros({H}, opts).to(dev);
            model.W["fusion.deep_expand_enc_hex.weight"] =
                (torch::randn({H, V74_HEX_FEAT_DIM}, opts) * stda).to(dev);
            model.W["fusion.deep_expand_enc_hex.bias"] = torch::zeros({H}, opts).to(dev);
            model.W["fusion.deep_expand_enc_byte.weight"] =
                (torch::randn({H, V74_BYTE_FEAT_DIM}, opts) * stda).to(dev);
            model.W["fusion.deep_expand_enc_byte.bias"] = torch::zeros({H}, opts).to(dev);
            model.W["fusion.deep_expand_enc_scale"] = torch::ones({3, H}, opts).to(dev);
        }
        if (add_hier) {
            int64_t hfu = f.hid;
            auto norm_rows = [&](int64_t rows, int64_t cols) {
                Tensor t = torch::randn({rows, cols}, opts);
                t = t / t.norm(2, 1, true).clamp_min(1e-6f);
                return t.to(dev);
            };
            model.W["fusion.deep_expand_hier.word_keys"] = norm_rows(hierN, hierK);
            model.W["fusion.deep_expand_hier.def_keys"] = norm_rows(hierN, hierK);
            model.W["fusion.deep_expand_hier.meta_keys"] = norm_rows(hierN, hierK);
            model.W["fusion.deep_expand_hier.word_values"] =
                (torch::randn({hierN, 8}, opts) * 0.02f).to(dev);
            model.W["fusion.deep_expand_hier.def_values"] =
                (torch::randn({hierN, 8}, opts) * 0.02f).to(dev);
            model.W["fusion.deep_expand_hier.meta_values"] =
                (torch::randn({hierN, 8}, opts) * 0.02f).to(dev);
            model.W["fusion.deep_expand_hier.q_proj.weight"] =
                (torch::randn({hierK, hfu}, opts) / std::sqrt((float)hfu)).to(dev);
            model.W["fusion.deep_expand_hier.q_proj.bias"] =
                torch::zeros({hierK}, opts).to(dev);
            model.W["fusion.deep_expand_hier.wd.weight"] =
                (torch::randn({hierK, hierK}, opts) / std::sqrt((float)hierK)).to(dev);
            model.W["fusion.deep_expand_hier.wd.bias"] =
                torch::zeros({hierK}, opts).to(dev);
            model.W["fusion.deep_expand_hier.dm.weight"] =
                (torch::randn({hierK, hierK}, opts) / std::sqrt((float)hierK)).to(dev);
            model.W["fusion.deep_expand_hier.dm.bias"] =
                torch::zeros({hierK}, opts).to(dev);
            model.W["fusion.deep_expand_hier.read_gate"] =
                torch::zeros({8}, opts).to(dev);
            model.W["fusion.deep_expand_hier.log_temps"] =
                torch::zeros({3}, opts).to(dev);
            model.W["fusion.deep_expand_hier.layer_mix"] =
                torch::zeros({3}, opts).to(dev);
            model.W["fusion.deep_expand_hier.unit_valid"] =
                torch::ones({hierN}, opts).to(dev);
        }
        for (int64_t bi = existing; bi < blocks; ++bi) {
            string p = "fusion.deep_expand." + std::to_string(bi);
            model.W[p + ".norm.weight"] = torch::ones({H}, opts).to(dev);
            model.W[p + ".norm.bias"] = torch::zeros({H}, opts).to(dev);
            if (arch == "symbiotic") {
                float std2 = 1.0f / std::sqrt((float)(2 * H));
                model.W[p + ".gate.weight"] =
                    (torch::randn({1, H}, opts) * stdv).to(dev);
                model.W[p + ".gate.bias"] = torch::zeros({1}, opts).to(dev);
                model.W[p + ".layer_scale"] = torch::full({H}, 0.1f, opts).to(dev);
                model.W[p + ".w13.weight"] =
                    (torch::randn({2 * H, H}, opts) * stdv).to(dev);
                model.W[p + ".w2.weight"] =
                    (torch::randn({H, H}, opts) * std2).to(dev);
            } else {
                model.W[p + ".fc1.weight"] =
                    (torch::randn({H, H}, opts) * stdv).to(dev);
                model.W[p + ".fc1.bias"] = torch::zeros({H}, opts).to(dev);
                model.W[p + ".fc2.weight"] = torch::zeros({H, H}, opts).to(dev);
                model.W[p + ".fc2.bias"] = torch::zeros({H}, opts).to(dev);
            }
        }
        f.deep_expand_blocks = (int)blocks;
        f.deep_expand_hid = (int)H;
        f.deep_expand_arch = arch;
        f.deep_expand_hex = want_hex;
        if (add_hier) {
            f.deep_expand_hier_units = (int)hierN;
            f.deep_expand_hier_dim = (int)hierK;
        }
        int64_t new_params = v74_param_count(model.W);
        int64_t expected = params + (blocks - existing) * block_cost +
                           (add_out ? out_cost : 0) + (add_ana ? ana_cost : 0) +
                           (add_hier ? hier_cost : 0);
        if (new_params != expected)
            throw std::runtime_error("v74-expand parameter accounting mismatch");
        if (new_params > 500000000LL)
            throw std::runtime_error("v74-expand would exceed 500M parameter budget");
        string out = args.get("out", "");
        if (out.empty()) throw std::runtime_error("v74-expand requires --out path.raw");
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_EXPANDED arch=" << arch
                  << " hex=" << want_hex
                  << " blocks=" << blocks
                  << " added=" << (blocks - existing)
                  << " hidden=" << H
                  << " block_cost=" << block_cost
                  << " analytic_cost=" << ana_cost
                  << " hier_units=" << (int)hierN
                  << " hier_dim=" << (int)hierK
                  << " hier_cost=" << hier_cost
                  << " old_params=" << params
                  << " params=" << new_params
                  << " budget=500000000 headroom=" << (500000000LL - new_params)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-build-hier-memory") {
        auto& f = model.cfg.fusion;
        int64_t N = f.deep_expand_hier_units, K = f.deep_expand_hier_dim;
        if (N <= 0 || K <= 0 || !model.has("fusion.deep_expand_hier.word_keys"))
            throw std::runtime_error("v74-build-hier-memory: checkpoint has no hierarchy units; run v74-expand --expand-arch symbiotic first");
        string corpus = args.get("corpus", args.get("raw", ""));
        if (corpus.empty()) throw std::runtime_error("v74-build-hier-memory requires --corpus");
        string out = args.get("out", "");
        if (out.empty()) {
            if (file_is_zip(ckpt)) throw std::runtime_error("v74-build-hier-memory requires --out for .pt input");
            out = ckpt;
        }
        auto raw = v74_read_file_bytes(corpus);
        auto lines = v74_split_lines(raw, 2, 0);
        int64_t want = std::min<int64_t>(args.i("n-units", N), N);
        if (args.has("mix") && !args.get("mix", "").empty()) {
            struct HierSrc { vector<vector<uint8_t>> ls; double weight = 1.0; };
            vector<HierSrc> hs;
            hs.push_back({std::move(lines), 1.0});
            std::stringstream ms(args.get("mix", ""));
            string tok;
            while (std::getline(ms, tok, ';')) {
                tok = v74_trim(tok);
                if (tok.empty()) continue;
                string path = tok;
                double w = 1.0;
                auto colon = tok.rfind(':');
                if (colon != string::npos && colon + 1 < tok.size()) {
                    try {
                        size_t ep = 0;
                        double v = std::stod(tok.substr(colon + 1), &ep);
                        if (ep == tok.size() - colon - 1) { path = tok.substr(0, colon); w = v; }
                    } catch (...) {}
                }
                auto rr = v74_read_file_bytes(path);
                auto ll = v74_split_lines(rr, 2, 0);
                if (w > 0.0) hs.push_back({std::move(ll), w});
            }
            double tw = 0.0;
            for (auto& s : hs) tw += s.weight;
            vector<vector<uint8_t>> combined;
            combined.reserve((size_t)N);
            vector<size_t> pos(hs.size(), 0);
            int64_t remaining = want;
            for (size_t i = 0; i < hs.size() && remaining > 0; ++i) {
                int64_t quota = (i + 1 == hs.size())
                                    ? remaining
                                    : (int64_t)std::floor((double)want * hs[i].weight / tw);
                quota = std::min<int64_t>(quota, remaining);
                while (quota > 0 && pos[i] < hs[i].ls.size()) {
                    combined.push_back(hs[i].ls[pos[i]++]);
                    --quota;
                    --remaining;
                }
            }
            for (size_t i = 0; i < hs.size() && remaining > 0; ++i)
                while (remaining > 0 && pos[i] < hs[i].ls.size()) {
                    combined.push_back(hs[i].ls[pos[i]++]);
                    --remaining;
                }
            lines.swap(combined);
        }
        int64_t used = std::min<int64_t>(want, (int64_t)lines.size());
        int64_t D = model.cfg.core.d_model;
        auto pot = torch::TensorOptions().dtype(torch::kFloat32);
        torch::manual_seed((uint64_t)args.i("seed", 7401) ^ 0x9e3779b97f4a7c15ULL);
        auto P = torch::randn({K, D}, pot) / std::sqrt((float)D);
        auto encode_mean = [&](const vector<uint8_t>& s) -> Tensor {
            if (s.empty()) return torch::zeros({K}, pot);
            vector<float> bv((size_t)s.size() * 8);
            for (size_t i = 0; i < s.size(); ++i)
                for (int k = 0; k < 8; ++k) bv[i * 8 + (size_t)k] = BIT_VAL[s[i]][k];
            auto inp = torch::from_blob(bv.data(), {1, (int64_t)s.size(), 8}, pot)
                           .clone().to(dev);
            Tensor h;
            {
                torch::NoGradGuard ng;
                h = model.bit_core_encode(inp);
            }
            auto mean = h.mean(1).squeeze(0).to(torch::kCPU, torch::kFloat32).contiguous();
            auto q = P.matmul(mean);
            return l2norm(q.unsqueeze(0), -1).squeeze(0);
        };
        auto bit_logits_from_bytes = [&](const vector<uint8_t>& s) {
            vector<float> outv(8, 0.0f);
            for (int b = 0; b < 8; ++b) {
                double ones = 0.0, zeros = 0.0;
                for (uint8_t c : s) { if ((c >> (7 - b)) & 1) ones += 1.0; else zeros += 1.0; }
                outv[(size_t)b] = (float)std::log((ones + 1.0) / (zeros + 1.0));
            }
            return outv;
        };
        auto meta_vec = [&](const vector<uint8_t>& word, const vector<uint8_t>& def,
                            const vector<uint8_t>& full) {
            vector<float> mv((size_t)K, 0.0f);
            auto cls = [](uint8_t c) -> int {
                if (c == 9 || c == 10 || c == 13 || c == 32) return 0;
                if (c >= 'a' && c <= 'z') return 1;
                if (c >= 'A' && c <= 'Z') return 2;
                if (c >= '0' && c <= '9') return 3;
                if (c >= 33 && c <= 126) return 4;
                return 5;
            };
            auto frac=[&](const vector<uint8_t>& s,int c)->float{
                if (s.empty()) return 0.0f;
                size_t n=0; for(uint8_t b:s) if(cls(b)==c) ++n;
                return (float)((double)n/(double)s.size());
            };
            auto setv=[&](int i,float v){ if(i>=0 && i<K) mv[(size_t)i]=v; };
            setv(0,(float)(std::log1p((double)word.size())/8.0));
            setv(1,(float)(std::log1p((double)def.size())/8.0));
            for(int c=0;c<6;++c){ setv(2+c,frac(word,c)); setv(8+c,frac(def,c)); }
            if(K>14){
                size_t cnt[16]={0}; size_t tot=0;
                for(uint8_t b:def){ if(tot<1000000000ULL){ cnt[(b>>4)&15]++; tot++; } }
                for(int n=0;n<16 && 14+n<K;++n) setv(14+n, tot? (float)((double)cnt[n]/(double)tot):0.0f);
            }
            if(K>30) setv(30, frac(full,4)+frac(full,1)+frac(full,2)+frac(full,3));
            if(K>31) setv(31, (float)((double)full.size()/256.0 > 1.0 ? 1.0 : (double)full.size()/256.0));
            for(int i=32;i<K;++i){
                uint64_t h=1469598103934665603ULL ^ (uint64_t)i;
                for(uint8_t b:full){ h ^= (uint64_t)b; h *= 1099511628211ULL; }
                h ^= h>>33; h *= 0xff51afd7ed558ccdULL; h ^= h>>33;
                setv(i, (float)((double)(h & 0xffff) / 32767.5 - 1.0));
            }
            double n2=0.0; for(float x:mv) n2+=(double)x*(double)x;
            n2=std::sqrt(n2); if(n2>1e-8) for(float& x:mv) x=(float)((double)x/n2);
            return mv;
        };
        vector<float> wk((size_t)N*(size_t)K,0.0f), dk((size_t)N*(size_t)K,0.0f);
        vector<float> mk((size_t)N*(size_t)K,0.0f);
        vector<float> wv((size_t)N*8,0.0f), dv((size_t)N*8,0.0f), mvv((size_t)N*8,0.0f);
        vector<float> valid((size_t)N, 0.0f);
        for (int64_t i = 0; i < used; ++i) {
            valid[(size_t)i] = 1.0f;
            const auto& line = lines[(size_t)i];
            size_t sep = std::string::npos;
            for (size_t j = 0; j + 1 < line.size(); ++j)
                if (line[j] == ':' && line[j + 1] == ' ') { sep = j; break; }
            vector<uint8_t> word, def;
            if (sep != std::string::npos) {
                word.assign(line.begin(), line.begin() + (long)sep);
                def.assign(line.begin() + (long)sep + 2, line.end());
            } else {
                word = line;
                def = line;
            }
            auto kw = encode_mean(word);
            auto kd = encode_mean(def);
            auto mv = meta_vec(word, def, line);
            auto kvt = kw.to(torch::kCPU, torch::kFloat32).contiguous();
            auto dvt = kd.to(torch::kCPU, torch::kFloat32).contiguous();
            const float* kp = kvt.data_ptr<float>();
            const float* dp = dvt.data_ptr<float>();
            for (int64_t k = 0; k < K; ++k) {
                wk[(size_t)i * (size_t)K + (size_t)k] = kp[k];
                dk[(size_t)i * (size_t)K + (size_t)k] = dp[k];
                mk[(size_t)i * (size_t)K + (size_t)k] = mv[(size_t)k];
            }
            auto vw = bit_logits_from_bytes(word);
            auto vd = bit_logits_from_bytes(def);
            auto vm = bit_logits_from_bytes(line);
            for (int b = 0; b < 8; ++b) {
                wv[(size_t)i * 8 + (size_t)b] = vw[(size_t)b];
                dv[(size_t)i * 8 + (size_t)b] = vd[(size_t)b];
                mvv[(size_t)i * 8 + (size_t)b] = vm[(size_t)b];
            }
            if ((i + 1) % 512 == 0)
                std::cout << "V74_HIER_BUILD units=" << (i + 1) << "\n" << std::flush;
        }
        auto make2 = [&](const vector<float>& data, int64_t r, int64_t c) {
            return torch::from_blob((void*)data.data(), {r, c}, pot).clone().to(dev);
        };
        model.W["fusion.deep_expand_hier.word_keys"] = make2(wk, N, K);
        model.W["fusion.deep_expand_hier.def_keys"] = make2(dk, N, K);
        model.W["fusion.deep_expand_hier.meta_keys"] = make2(mk, N, K);
        model.W["fusion.deep_expand_hier.word_values"] = make2(wv, N, 8);
        model.W["fusion.deep_expand_hier.def_values"] = make2(dv, N, 8);
        model.W["fusion.deep_expand_hier.meta_values"] = make2(mvv, N, 8);
        model.W["fusion.deep_expand_hier.unit_valid"] =
            torch::from_blob(valid.data(), {N}, pot).clone().to(dev);
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_HIER_MEMORY_BUILT units=" << N
                  << " used=" << used << " dim=" << K
                  << " lines_available=" << lines.size()
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-write-concept-field") {
        auto& f = model.cfg.fusion;
        bool has_cf = model.has("fusion.concept_field.word_keys") ||
                      (model.concept_param_backed() && model.has("fusion.param_field.unit_valid"));
        if (f.concept_field_units <= 0 || !has_cf)
            throw std::runtime_error("v74-write-concept-field: checkpoint has no concept field");
        string corpus = args.get("corpus", args.get("raw", ""));
        if (corpus.empty())
            throw std::runtime_error("v74-write-concept-field requires --corpus");
        string out = args.get("out", "");
        if (out.empty()) {
            if (file_is_zip(ckpt)) throw std::runtime_error("v74-write-concept-field requires --out for .pt input");
            out = ckpt;
        }
        auto raw = v74_read_file_bytes(corpus);
        auto lines = v74_load_text_lines(raw);
        int64_t max_c = args.i("max-concepts", (int64_t)lines.size());
        if (max_c > 0 && max_c < (int64_t)lines.size()) lines.resize((size_t)max_c);
        size_t pos = 0;
        int64_t written = model.concept_field_append(lines, pos, (int64_t)lines.size());
        int64_t cursor = model.concept_field_cursor();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_CONCEPT_FIELD_WRITTEN written=" << written
                  << " lines_available=" << lines.size()
                  << " cursor=" << cursor
                  << " capacity=" << f.concept_field_units
                  << " free=" << (f.concept_field_units - cursor)
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-write-lexicon") {
        if (model.cfg.lex.concepts <= 0)
            throw std::runtime_error("v74-write-lexicon: checkpoint has no definition_lexicon");
        if (args.has("members") && args.i("members", model.cfg.lex.members) != model.cfg.lex.members)
            throw std::runtime_error("v74-write-lexicon: --members does not match checkpoint");
        string corpus = args.get("corpus", args.get("raw", ""));
        if (corpus.empty()) throw std::runtime_error("v74-write-lexicon requires --corpus");
        string out = args.get("out", "");
        if (out.empty()) {
            if (file_is_zip(ckpt)) throw std::runtime_error("v74-write-lexicon requires --out for .pt input");
            out = ckpt;
        }
        auto raw = v74_read_file_bytes(corpus);
        int64_t min_len = args.i("min-len", model.cfg.lex.members + 1);
        int64_t max_len = args.i("max-len", 0);
        auto lines = v74_split_lines(raw, min_len, max_len);
        if (!args.has("no-shuffle") && args.b("shuffle", true))
            v74_shuffle_lines(lines, (uint64_t)args.i("seed", 7401));
        int64_t n_store = std::min<int64_t>(args.i("n-store", 65536), lines.size());
        string policy = args.get("policy", args.get("write-policy", "reject"));
        int64_t concepts_written = 0, entries = 0, lines_done = 0, refused = 0;
        for (int64_t li = 0; li < n_store; ++li) {
            const auto& ln = lines[(size_t)li];
            int64_t T = (int64_t)ln.size() - 1;
            if (T <= 0) continue;
            Tensor inp, tgt_bits;
            v74_make_bit_tensors(ln, 0, T, dev, inp, tgt_bits);
            Tensor h;
            {
                torch::NoGradGuard ng;
                h = model.bit_core_encode(inp);
            }
            auto tgtb = v74_byte_targets(ln, dev);
            auto res = model.lex_write_full_definition(h, tgtb, policy, -1);
            if (res.first.empty()) {
                ++refused;
                if (policy == "reject") break;
            } else {
                concepts_written += (int64_t)res.first.size();
                entries += res.second;
                ++lines_done;
            }
            if ((li + 1) % 1000 == 0) {
                int64_t used = (model.W.at("definition_lexicon.concept_used") > 0).sum().item<int64_t>();
                std::cout << "V74_LEXICON_WRITE lines=" << (li + 1)
                          << " concepts=" << concepts_written
                          << " entries=" << entries
                          << " used=" << used << "\n" << std::flush;
            }
        }
        save_v74_raw(out, model, nullptr);
        int64_t used = (model.W.at("definition_lexicon.concept_used") > 0).sum().item<int64_t>();
        std::cout << "V74_LEXICON_WRITE_DONE lines=" << lines_done
                  << " concepts_written=" << concepts_written
                  << " entries=" << entries
                  << " used=" << used
                  << " free=" << (model.cfg.lex.concepts - used)
                  << " refused=" << refused
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-write-defmem") {
        string attr = args.get("memory", args.get("memory-attr", "definition_memory2"));
        string p;
        DefMemCfg dc;
        if (attr == "definition_memory") { p = attr; dc = model.cfg.dm1; }
        else if (attr == "definition_memory2") { p = attr; dc = model.cfg.dm2; }
        else throw std::runtime_error("v74-write-defmem: --memory must be definition_memory or definition_memory2");
        if (dc.slots <= 0) throw std::runtime_error("v74-write-defmem: checkpoint has no " + attr);
        string corpus = args.get("corpus", args.get("raw", ""));
        if (corpus.empty()) throw std::runtime_error("v74-write-defmem requires --corpus");
        string out = args.get("out", "");
        if (out.empty()) {
            if (file_is_zip(ckpt)) throw std::runtime_error("v74-write-defmem requires --out for .pt input");
            out = ckpt;
        }
        auto raw = v74_read_file_bytes(corpus);
        string wmode = args.get("mode", "store_lines");
        if (wmode != "store_lines" && wmode != "error_gated" && wmode != "both")
            throw std::runtime_error("v74-write-defmem: --mode must be store_lines|error_gated|both");
        float target_strength = args.f("target-strength", 4.0f);
        float eta = args.f("eta", 1.0f);
        string policy = args.get("write-policy", args.get("policy", "reject"));
        int64_t seed = args.i("seed", 0);
        int64_t total_written = 0, stored = 0, failed = 0, chunks = 0;
        if (wmode == "error_gated" || wmode == "both") {
            int64_t seq = args.i("seq", 2048);
            int64_t max_chunks = args.i("max-chunks", 64);
            int64_t top_k = args.i("top-per-chunk", 64);
            int64_t max_start = (int64_t)raw.size() - (seq + 1);
            if (max_start <= 1) throw std::runtime_error("v74-write-defmem: corpus too short for error_gated");
            int64_t count = std::min<int64_t>(max_chunks, max_start);
            vector<int64_t> starts;
            for (int64_t i = 0; i < count; ++i) {
                double v = (count <= 1) ? 0.0
                                        : (double)i * (double)(max_start - 1) / (double)(count - 1);
                starts.push_back((int64_t)v);
            }
            std::mt19937_64 rng((uint64_t)seed + 11);
            std::shuffle(starts.begin(), starts.end(), rng);
            for (int64_t si = 0; si < (int64_t)starts.size(); ++si) {
                int64_t off = starts[(size_t)si];
                Tensor inp, tgt;
                v74_make_bit_tensors(raw, off, seq, dev, inp, tgt);
                auto out_full = model.forward_components(inp, tgt, Tensor(), Tensor());
                auto lf = out_full.first.to(torch::kFloat32);
                auto yf = tgt.to(torch::kFloat32);
                auto maxv = torch::maximum(lf, torch::zeros_like(lf));
                auto bce = maxv - lf * yf + torch::log1p(torch::exp(-lf.abs()));
                auto loss = bce.mean(-1).reshape({seq});
                int64_t k = std::min<int64_t>(top_k, seq);
                auto top = loss.topk(k);
                auto idx = std::get<1>(top);
                Tensor hc;
                {
                    torch::NoGradGuard ng;
                    hc = model.bit_core_encode(inp).squeeze(0).index_select(0, idx);
                }
                vector<int64_t> yv((size_t)seq);
                for (int64_t i = 0; i < seq; ++i) yv[(size_t)i] = (int64_t)raw[(size_t)(off + 1 + i)];
                auto yt = torch::from_blob(yv.data(), {seq},
                                           torch::TensorOptions().dtype(torch::kLong))
                              .clone().to(dev).index_select(0, idx);
                string xpolicy = (policy == "evict_unprotected") ? "evict_unprotected" : "reject";
                int64_t w = model.defmem_write_entries(p, dc, hc, yt, target_strength,
                                                       eta, -1, false, -1, xpolicy);
                total_written += w;
                ++chunks;
                if ((si + 1) % 20 == 0)
                    std::cout << "V74_DEFMEM_ERROR_WRITE chunks=" << (si + 1)
                              << " wrote=" << total_written << "\n" << std::flush;
            }
        }
        if (wmode == "store_lines" || wmode == "both") {
            int64_t min_len = args.i("min-len", 64);
            int64_t max_len = args.i("max-len", 220);
            int64_t n_lines = args.i("n-lines", 32);
            bool protect = args.b("protect-lines", false);
            auto lines = v74_split_lines(raw, min_len, max_len);
            if (!args.has("no-shuffle") && args.b("shuffle", true))
                v74_shuffle_lines(lines, (uint64_t)seed);
            for (const auto& ln : lines) {
                if (stored >= n_lines) break;
                int64_t T = (int64_t)ln.size() - 1;
                if (T <= 0) continue;
                Tensor inp, tgt_bits;
                v74_make_bit_tensors(ln, 0, T, dev, inp, tgt_bits);
                Tensor h;
                {
                    torch::NoGradGuard ng;
                    h = model.bit_core_encode(inp);
                }
                auto yt = v74_byte_targets(ln, dev);
                int64_t w = 0, cid = -1;
                if (dc.concept_capacity > 0) {
                    auto r = model.defmem_write_definition_sequence(
                        p, dc, h, yt, protect, target_strength, eta, -1, policy, false);
                    cid = r.first;
                    w = r.second;
                } else {
                    w = model.defmem_write_entries(p, dc, h, yt, target_strength,
                                                   eta, -1, protect, -1, policy);
                }
                (void)cid;
                if (w <= 0) { ++failed; continue; }
                ++stored;
                total_written += w;
            }
        }
        save_v74_raw(out, model, nullptr);
        int64_t slots_used = (model.W.at(p + ".slot_used") > 0).sum().item<int64_t>();
        int64_t concepts_used = dc.concept_capacity > 0 && model.has(p + ".concept_used")
                                    ? (model.W.at(p + ".concept_used") > 0).sum().item<int64_t>()
                                    : 0;
        std::cout << "V74_DEFMEM_WRITE_DONE memory=" << attr
                  << " mode=" << wmode
                  << " stored_lines=" << stored
                  << " failed_lines=" << failed
                  << " error_chunks=" << chunks
                  << " written=" << total_written
                  << " slots_used=" << slots_used
                  << " concepts_used=" << concepts_used
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-inc-check") {
        vector<uint8_t> seq;
        if (args.has("raw")) {
            auto raw = v74_read_file_bytes(args.get("raw"));
            int64_t off = args.i("offset", 0);
            int64_t len = args.i("length", 64);
            if (off < 0 || len <= 0 || off + len > (int64_t)raw.size())
                throw std::runtime_error("v74-inc-check: invalid raw slice");
            seq.assign(raw.begin() + off, raw.begin() + off + len);
        } else {
            string ps = args.get("prompt",
                "Once upon a time, there was a little girl named Lily.");
            seq.assign(ps.begin(), ps.end());
        }
        int T = (int)seq.size();
        if (T <= 0) throw std::runtime_error("v74-inc-check: empty sequence");
        vector<float> pv((size_t)T * 8);
        for (int i = 0; i < T; ++i)
            for (int k = 0; k < 8; ++k)
                pv[(size_t)i * 8 + k] = BIT_VAL[seq[(size_t)i]][k];
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        auto bits = torch::from_blob(pv.data(), {1, T, 8},
                                     torch::TensorOptions().dtype(torch::kFloat32))
                        .clone().to(dev);
        torch::NoGradGuard ng;
        bool old_training = model.training;
        model.training = false;
        auto hc_full = model.bit_core_encode(bits);
        auto hn_full = model.nt_forward(bits);
        auto hb_full = model.bt_forward(bits);
        Tensor bh_full;
        if (model.cfg.lb.dim > 0) {
            auto dummy_tgt = torch::zeros({1, T, 8}, opts);
            auto lbr = model.long_branch_forward(
                bits, dummy_tgt, Tensor(), Tensor());
            bh_full = lbr.second;
        }
        auto p_full = model.parse_forward(bits);
        V74IncrementalCache ic;
        float e_hc = 0.0f, e_hn = 0.0f, e_hb = 0.0f;
        float e_branch = 0.0f, e_parse = 0.0f;
        auto maxdiff = [](float a, const Tensor& x, const Tensor& y) {
            float d = (x - y).abs().max().item<float>();
            return std::max(a, d);
        };
        for (int i = 0; i < T; ++i) {
            auto tok = bits.slice(1, i, i + 1);
            auto hci = model.bit_core_step(tok, ic);
            e_hc = maxdiff(e_hc, hci, hc_full.slice(1, i, i + 1));
            auto hni = model.nt_step(tok, ic);
            e_hn = maxdiff(e_hn, hni, hn_full.slice(1, i, i + 1));
            auto hbi = model.bt_step(tok, ic);
            e_hb = maxdiff(e_hb, hbi, hb_full.slice(1, i, i + 1));
            if (bh_full.defined()) {
                auto bhi = model.long_branch_step(tok, ic);
                e_branch = maxdiff(e_branch, bhi,
                                   bh_full.slice(1, i, i + 1));
            }
            if (p_full.defined()) {
                auto pi = model.parse_step(tok, ic);
                e_parse = maxdiff(e_parse, pi,
                                  p_full.slice(1, i, i + 1));
            }
        }
        model.training = old_training;
        float worst = std::max({e_hc, e_hn, e_hb, e_branch, e_parse});
        std::cout << std::setprecision(8)
                  << "V74_INC_CHECK T=" << T
                  << " hc=" << e_hc << " hn=" << e_hn
                  << " hb=" << e_hb << " branch=" << e_branch
                  << " parse=" << e_parse << " worst=" << worst << "\n";
        return worst <= 1e-2f ? 0 : 2;
    }
    if (mode == "v74-train") {
        int64_t seq = args.i("seq", 256);
        if (seq < 1) throw std::runtime_error("v74-train: --seq must be positive");
        struct TrainSrc {
            string path;
            vector<uint8_t> raw;
            vector<std::pair<int64_t, int64_t>> ranges;
            int64_t total = 0;
            double weight = 1.0;
        };
        vector<TrainSrc> sources;
        auto add_source = [&](const string& path, double weight) {
            if (path.empty()) throw std::runtime_error("v74-train: empty corpus path");
            if (weight <= 0.0) throw std::runtime_error("v74-train: corpus weight must be >0");
            TrainSrc s;
            s.path = path;
            s.weight = weight;
            s.raw = v74_read_file_bytes(path);
            int64_t n = (int64_t)s.raw.size();
            int64_t holdout = args.has("holdout-bytes")
                                  ? args.i("holdout-bytes", 2000000)
                                  : (n > 2000000 ? 2000000 : 0);
            int64_t excl_lo = args.has("exclude-lo")
                                  ? args.i("exclude-lo", 0)
                                  : (n >= 17508192 ? 17500000 : 0);
            int64_t excl_hi = args.has("exclude-hi")
                                  ? args.i("exclude-hi", 0)
                                  : (n >= 17508192 ? 17508192 : 0);
            int64_t max_off = n - holdout - seq;
            if (max_off <= 0)
                throw std::runtime_error("v74-train: raw too short after holdout: " + path);
            int64_t blo = std::max<int64_t>(0, excl_lo - seq);
            int64_t bhi = std::min<int64_t>(max_off, excl_hi);
            if (excl_hi > excl_lo && blo < bhi) {
                if (blo > 0) s.ranges.push_back({0, blo});
                if (bhi < max_off) s.ranges.push_back({bhi, max_off});
            } else {
                s.ranges.push_back({0, max_off});
            }
            for (auto& r : s.ranges) s.total += r.second - r.first;
            if (s.total <= 0)
                throw std::runtime_error("v74-train: no allowed offsets in " + path);
            std::cout << "V74_TRAIN_CORPUS path=" << path
                      << " bytes=" << n << " offsets=" << s.total
                      << " weight=" << weight << "\n";
            sources.push_back(std::move(s));
        };
        string train_path = args.get("raw", args.get("train-raw", ""));
        if (train_path.empty() && !args.has("mix"))
            throw std::runtime_error("v74-train requires --raw train.raw and/or --mix");
        if (!train_path.empty())
            add_source(train_path, (double)args.f("raw-weight", 1.0f));
        if (args.has("mix")) {
            string mix = args.get("mix", "");
            std::stringstream ms(mix);
            string tok;
            while (std::getline(ms, tok, ';')) {
                size_t a = tok.find_first_not_of(" \t\r\n");
                size_t b = tok.find_last_not_of(" \t\r\n");
                if (a == string::npos) continue;
                tok = tok.substr(a, b - a + 1);
                string path = tok;
                double w = 1.0;
                auto colon = tok.rfind(':');
                if (colon != string::npos && colon + 1 < tok.size()) {
                    try {
                        size_t endp = 0;
                        double val = std::stod(tok.substr(colon + 1), &endp);
                        if (endp == tok.size() - colon - 1) {
                            path = tok.substr(0, colon);
                            w = val;
                        }
                    } catch (...) {}
                }
                add_source(path, w);
            }
        }
        if (sources.empty()) throw std::runtime_error("v74-train: no corpora configured");
        double total_weight = 0.0;
        int64_t total_offsets = 0;
        for (auto& s : sources) { total_weight += s.weight; total_offsets += s.total; }
        if (params > 500000000LL)
            throw std::runtime_error("v74-train: parameter budget exceeded (>500M)");
        string scope = args.get("train-scope", "expand");
        if (scope != "expand" && scope != "all")
            throw std::runtime_error("v74-train: --train-scope must be expand|all");
        if (scope == "expand" && model.cfg.fusion.deep_expand_blocks <= 0)
            throw std::runtime_error("v74-train: no expansion blocks; run v74-expand or use --train-scope all");
        int64_t trainable = 0;
        vector<string> train_keys;
        for (auto& kv : model.W) {
            const string& k = kv.first;
            bool is_param = k.rfind("__", 0) != 0 && !v74_is_buffer_key(k);
            bool tr = is_param &&
                      (scope == "all" ||
                       (scope == "expand" && v74_is_expand_key(k)));
            kv.second.requires_grad_(tr);
            if (tr) { trainable += kv.second.numel(); train_keys.push_back(k); }
        }
        if (trainable <= 0) throw std::runtime_error("v74-train: no trainable parameters selected");
        float lr = args.f("lr", 1e-4f);
        float wd = args.f("weight-decay", args.f("wd", 0.0f));
        float grad_clip = args.f("grad-clip", 1.0f);
        float aux_weight = args.f("aux-weight", 0.2f);
        if (aux_weight < 0.0f)
            throw std::runtime_error("v74-train: --aux-weight must be >=0");
        bool use_amp = args.has("amp") ? args.b("amp", true) : false;
        string amp_dtype = args.get("amp-dtype", "bf16");
        at::ScalarType amp_scalar = (amp_dtype == "fp16" || amp_dtype == "half")
                                        ? at::kHalf : at::kBFloat16;
        bool profile_train = std::getenv("V74_PROFILE_TRAIN") != nullptr;
        string lr_schedule = args.get("lr-schedule", "constant");
        if (lr_schedule != "constant" && lr_schedule != "cosine")
            throw std::runtime_error("v74-train: --lr-schedule must be constant|cosine");
        int64_t warmup_steps = args.i("warmup-steps", 0);
        float min_lr_ratio = args.f("min-lr-ratio", 0.05f);
        if (warmup_steps < 0 || min_lr_ratio < 0.0f || min_lr_ratio > 1.0f)
            throw std::runtime_error("v74-train: invalid LR schedule parameters");
        float ema_decay = args.f("ema-decay", 0.0f);
        if (ema_decay < 0.0f || ema_decay >= 1.0f)
            throw std::runtime_error("v74-train: --ema-decay must be 0..<1");
        int64_t eval_slices = args.i("eval-slices", 1);
        if (eval_slices < 1) throw std::runtime_error("v74-train: --eval-slices must be >=1");
        string ema_out = args.get("ema-out", "");
        string concept_stream_path = args.get("concept-stream", "");
        int64_t concept_writes_per_step = args.i("concept-writes-per-step", 0);
        vector<string> concept_stream_lines;
        size_t concept_stream_pos = 0;
        int64_t concept_written = 0;
        std::unique_ptr<V74ConceptPrefetch> prefetch;
        if (concept_writes_per_step < 0)
            throw std::runtime_error("v74-train: --concept-writes-per-step must be >=0");
        if (!concept_stream_path.empty()) {
            bool has_cf = model.has("fusion.concept_field.word_keys") ||
                          (model.concept_param_backed() && model.has("fusion.param_field.unit_valid") &&
                           model.has("definition_lexicon.member_keys"));
            if (model.cfg.fusion.concept_field_units <= 0 || !has_cf)
                throw std::runtime_error("v74-train: --concept-stream requires concept field");
            if (concept_writes_per_step <= 0)
                throw std::runtime_error("v74-train: --concept-stream requires --concept-writes-per-step >0");
            auto craw = v74_read_file_bytes(concept_stream_path);
            concept_stream_lines = v74_load_text_lines(craw);
            prefetch = std::make_unique<V74ConceptPrefetch>();
            prefetch->start(concept_stream_lines, concept_writes_per_step,
                            model.cfg.fusion.concept_field_dim, 4);
            std::cout << "V74_TRAIN_CONCEPT_STREAM path=" << concept_stream_path
                      << " lines=" << concept_stream_lines.size()
                      << " writes_per_step=" << concept_writes_per_step
                      << " capacity=" << model.cfg.fusion.concept_field_units
                      << " threads=bit_hex_byte_prefetch\n";
        } else if (concept_writes_per_step > 0) {
            throw std::runtime_error("v74-train: --concept-writes-per-step requires --concept-stream");
        }
        int64_t steps = args.i("steps", 10);
        double duration = args.f("duration-seconds", 0.0);
        bool time_mode = duration > 0.0;
        if (!time_mode && steps <= 0)
            throw std::runtime_error("v74-train: --steps must be >0 or set --duration-seconds");
        int64_t batch = args.i("batch", 1);
        int64_t seed = args.i("seed", 7401);
        int64_t log_every = args.i("log-every", 1);
        int64_t eval_every = args.i("eval-every", 0);
        int64_t save_every = args.i("save-every", 0);
        bool no_save = args.has("no-save") && args.b("no-save", true);
        int64_t curriculum_stages = args.i("curriculum-stages", 1);
        if (curriculum_stages < 1) curriculum_stages = 1;
        string out = args.get("out", "");
        if (out.empty()) {
            if (file_is_zip(ckpt)) throw std::runtime_error("v74-train requires --out for .pt input");
            out = ckpt;
        }
        string val_path = args.get("val-raw", "");
        vector<uint8_t> val_raw;
        int64_t eval_len = 0, eval_off = args.i("eval-offset", 0);
        vector<int64_t> eval_offsets;
        if (!val_path.empty()) {
            val_raw = v74_read_file_bytes(val_path);
            eval_len = args.i("eval-len", std::min<int64_t>(1024, (int64_t)val_raw.size() - 1));
            if (eval_off < 0 || eval_off + eval_len > (int64_t)val_raw.size() || eval_len < 2)
                throw std::runtime_error("v74-train: invalid --val-raw slice");
            int64_t max_off = (int64_t)val_raw.size() - eval_len;
            if (eval_slices <= 1) {
                eval_offsets.push_back(eval_off);
            } else {
                for (int64_t i = 0; i < eval_slices; ++i) {
                    int64_t off = eval_off +
                                  (max_off - eval_off) * i / (eval_slices - 1);
                    eval_offsets.push_back(off);
                }
            }
        }
        AdamW opt(lr, wd);
        opt.module_lr_mult = args.f("module-lr-mult", 1.0f);
        opt.thought_lr_mult = args.f("thought-lr-mult", 1.0f);
        opt.field_lr_mult = args.f("field-lr-mult", 1.0f);
        if (!args.has("fresh-optimizer") && model.opt.count("__opt_step")) {
            opt.load_from_map(model.opt, dev);
            std::cout << "V74_TRAIN_RESUME opt_step=" << opt.step << "\n";
        }
        string best_out = args.get("best-out", "");
        double best_min_delta = args.f("best-min-delta", 0.0);
        string manifest_path = args.get("manifest", "");
        int64_t patience = args.i("early-stop-patience", 0);
        double best_val = 1e9;
        int64_t best_step = opt.step;
        string best_kind = "raw";
        double last_ema_val = -1.0;
        bool early_stop = false;
        int64_t bad_evals = 0;
        bool single_epoch = args.has("single-epoch");
        vector<std::pair<size_t, int64_t>> epoch_pool;
        size_t epoch_pos = 0;
        bool use_ema = ema_decay > 0.0f;
        std::map<string, Tensor> ema;
        if (use_ema) {
            torch::NoGradGuard ng;
            for (auto& k : train_keys)
                ema[k] = model.W.at(k).detach().clone();
        }
        double t0 = now_s();
        auto write_manifest = [&](const string& mpath, const string& ckpt_path,
                                  int64_t step, double cur_val, double best_val_) {
            if (mpath.empty()) return;
            std::ofstream mf(mpath);
            if (!mf) return;
            mf << "{\n";
            mf << "  \"format\": \"sscf-bitfirst-unified-v5\",\n";
            mf << "  \"checkpoint\": \"" << ckpt_path << "\",\n";
            mf << "  \"step\": " << step << ",\n";
            mf << "  \"val_bpb\": " << cur_val << ",\n";
            mf << "  \"best_val_bpb\": " << best_val_ << ",\n";
            mf << "  \"best_val_step\": " << best_step << ",\n";
            mf << "  \"params\": " << v74_param_count(model.W) << ",\n";
            mf << "  \"trainable_params\": " << trainable << ",\n";
            mf << "  \"expand_blocks\": " << model.cfg.fusion.deep_expand_blocks << ",\n";
            mf << "  \"expand_arch\": \"" << model.cfg.fusion.deep_expand_arch << "\",\n";
            mf << "  \"expand_hex\": " << model.cfg.fusion.deep_expand_hex << ",\n";
            mf << "  \"hier_units\": " << model.cfg.fusion.deep_expand_hier_units << ",\n";
            mf << "  \"hier_dim\": " << model.cfg.fusion.deep_expand_hier_dim << ",\n";
            mf << "  \"thought_dim\": " << model.cfg.fusion.deep_expand_thought_dim << ",\n";
            mf << "  \"superpos_dim\": " << model.cfg.fusion.deep_expand_superpos_dim << ",\n";
            mf << "  \"superpos_loop\": " << model.cfg.fusion.deep_expand_superpos_loop << ",\n";
            mf << "  \"meta_monitor\": " << model.cfg.fusion.deep_expand_meta_monitor << ",\n";
            mf << "  \"concept_field_units\": " << model.cfg.fusion.concept_field_units << ",\n";
            mf << "  \"concept_field_dim\": " << model.cfg.fusion.concept_field_dim << ",\n";
            mf << "  \"concept_field_param_backed\": " << model.cfg.fusion.concept_field_param_backed << ",\n";
            mf << "  \"concept_cursor\": " << model.concept_field_cursor() << ",\n";
            mf << "  \"concept_written\": " << concept_written << ",\n";
            mf << "  \"train_scope\": \"" << scope << "\",\n";
            mf << "  \"aux_weight\": " << aux_weight << ",\n";
            mf << "  \"lr\": " << lr << ",\n";
            mf << "  \"lr_schedule\": \"" << lr_schedule << "\",\n";
            mf << "  \"warmup_steps\": " << warmup_steps << ",\n";
            mf << "  \"min_lr_ratio\": " << min_lr_ratio << ",\n";
            mf << "  \"module_lr_mult\": " << opt.module_lr_mult << ",\n";
            mf << "  \"thought_lr_mult\": " << opt.thought_lr_mult << ",\n";
            mf << "  \"field_lr_mult\": " << opt.field_lr_mult << ",\n";
            mf << "  \"ema_decay\": " << ema_decay << ",\n";
            mf << "  \"eval_slices\": " << eval_slices << ",\n";
            mf << "  \"best_val_kind\": \"" << best_kind << "\",\n";
            mf << "  \"weight_decay\": " << wd << ",\n";
            mf << "  \"batch\": " << batch << ",\n";
            mf << "  \"seq\": " << seq << ",\n";
            mf << "  \"seed\": " << seed << ",\n";
            mf << "  \"elapsed_sec\": " << (now_s() - t0) << ",\n";
            mf << "  \"corpora\": [";
            for (size_t i = 0; i < sources.size(); ++i) {
                if (i) mf << ", ";
                mf << "{\"path\": \"" << sources[i].path << "\", \"bytes\": "
                   << sources[i].raw.size() << ", \"offsets\": " << sources[i].total
                   << ", \"weight\": " << sources[i].weight << "}";
            }
            mf << "]\n}\n";
        };
        auto eval_slices_raw = [&]() -> double {
            if (eval_offsets.empty()) return -1.0;
            double sum = 0.0;
            for (int64_t off : eval_offsets)
                sum += v74_eval_raw_slice(model, val_raw, off, eval_len, dev);
            return sum / (double)eval_offsets.size();
        };
        std::map<string, Tensor> saved_for_ema;
        auto swap_to_ema = [&]() {
            if (!use_ema) return;
            saved_for_ema.clear();
            for (auto& k : train_keys) {
                saved_for_ema[k] = model.W.at(k);
                model.W[k] = ema.at(k);
            }
        };
        auto restore_from_ema = [&]() {
            for (auto& kv : saved_for_ema) model.W[kv.first] = kv.second;
            saved_for_ema.clear();
        };
        auto eval_now = [&](int64_t step) -> double {
            if (val_raw.empty()) return -1.0;
            double b_raw = eval_slices_raw();
            double b_ema = -1.0;
            if (use_ema) {
                swap_to_ema();
                b_ema = eval_slices_raw();
                restore_from_ema();
            }
            last_ema_val = b_ema;
            std::cout << std::setprecision(8) << "V74_TRAIN_EVAL step=" << step
                      << " val_bpb=" << b_raw;
            if (use_ema) std::cout << " ema_bpb=" << b_ema;
            std::cout << " slices=" << eval_offsets.size() << "\n" << std::flush;
            bool cand_is_ema = use_ema && b_ema < b_raw;
            double cand = cand_is_ema ? b_ema : b_raw;
            bool improved = false;
            if (step == 0) {
                if (cand < best_val) {
                    best_val = cand; best_step = 0;
                    best_kind = cand_is_ema ? "ema" : "raw";
                }
                bad_evals = 0;
            } else if (cand < best_val - best_min_delta) {
                best_val = cand;
                best_step = step;
                best_kind = cand_is_ema ? "ema" : "raw";
                bad_evals = 0;
                improved = true;
            } else {
                ++bad_evals;
            }
            if (improved && !best_out.empty()) {
                if (cand_is_ema) {
                    swap_to_ema();
                    save_v74_raw(best_out, model, nullptr);
                    restore_from_ema();
                } else {
                    save_v74_raw(best_out, model, &opt);
                }
                write_manifest(best_out + ".json", best_out, opt.step, cand, best_val);
                std::cout << "V74_TRAIN_BEST_SAVED step=" << opt.step
                          << " val_bpb=" << cand
                          << " kind=" << (cand_is_ema ? "ema" : "raw")
                          << " saved=" << best_out
                          << "\n" << std::flush;
            }
            if (patience > 0 && step > 0 && bad_evals >= patience) {
                early_stop = true;
                std::cout << "V74_TRAIN_EARLY_STOP step=" << step
                          << " bad_evals=" << bad_evals << "\n" << std::flush;
            }
            return b_raw;
        };
        std::cout << "V74_TRAIN_START params=" << params
                  << " trainable_params=" << trainable
                  << " scope=" << scope
                  << " expand_blocks=" << model.cfg.fusion.deep_expand_blocks
                  << " expand_arch=" << model.cfg.fusion.deep_expand_arch
                  << " expand_hex=" << model.cfg.fusion.deep_expand_hex
                  << " hier_units=" << model.cfg.fusion.deep_expand_hier_units
                  << " thought_dim=" << model.cfg.fusion.deep_expand_thought_dim
                  << " superpos_dim=" << model.cfg.fusion.deep_expand_superpos_dim
                  << " superpos_loop=" << model.cfg.fusion.deep_expand_superpos_loop
                  << " concept_units=" << model.cfg.fusion.concept_field_units
                  << " concept_dim=" << model.cfg.fusion.concept_field_dim
                  << " concept_param_backed=" << model.cfg.fusion.concept_field_param_backed
                  << " concept_writes_per_step=" << concept_writes_per_step
                  << " aux_weight=" << aux_weight
                  << " lr_schedule=" << lr_schedule
                  << " warmup_steps=" << warmup_steps
                  << " min_lr_ratio=" << min_lr_ratio
                  << " module_lr_mult=" << opt.module_lr_mult
                  << " thought_lr_mult=" << opt.thought_lr_mult
                  << " field_lr_mult=" << opt.field_lr_mult
                  << " ema_decay=" << ema_decay
                  << " eval_slices=" << eval_slices
                  << " steps=" << steps
                  << " duration_seconds=" << duration
                  << " batch=" << batch
                  << " seq=" << seq << " lr=" << lr
                  << " corpora=" << sources.size()
                  << " offsets=" << total_offsets << "\n" << std::flush;
        std::mt19937_64 rng((uint64_t)seed + (uint64_t)opt.step * 1000003ULL);
        if (single_epoch) {
            for (size_t si = 0; si < sources.size(); ++si)
                for (auto& r : sources[si].ranges)
                    for (int64_t off = r.first; off < r.second; off += seq)
                        epoch_pool.push_back({si, off});
            if (curriculum_stages > 1) {
                size_t np = epoch_pool.size();
                vector<std::pair<size_t, int64_t>> ordered;
                ordered.reserve(np);
                for (int64_t st = 0; st < curriculum_stages; ++st) {
                    size_t lo = np * (size_t)st / (size_t)curriculum_stages;
                    size_t hi = np * (size_t)(st + 1) / (size_t)curriculum_stages;
                    vector<std::pair<size_t, int64_t>> chunk(
                        epoch_pool.begin() + lo, epoch_pool.begin() + hi);
                    std::shuffle(chunk.begin(), chunk.end(), rng);
                    ordered.insert(ordered.end(), chunk.begin(), chunk.end());
                }
                epoch_pool.swap(ordered);
            } else {
                std::shuffle(epoch_pool.begin(), epoch_pool.end(), rng);
            }
            std::cout << "V74_TRAIN_EPOCH offsets=" << epoch_pool.size()
                      << " batch=" << batch
                      << " seq=" << seq
                      << " curriculum_stages=" << curriculum_stages
                      << "\n" << std::flush;
        }
        int64_t planned_steps = 0;
        if (single_epoch) planned_steps = (int64_t)(epoch_pool.size() / (size_t)batch);
        else if (!time_mode) planned_steps = steps;
        auto sample_ref = [&]() -> std::pair<size_t, int64_t> {
            if (single_epoch) {
                auto r = epoch_pool[epoch_pos++];
                return r;
            }
            std::uniform_real_distribution<double> wd(0.0, total_weight);
            double pick = wd(rng);
            size_t si = 0;
            for (; si + 1 < sources.size(); ++si) {
                if (pick < sources[si].weight) break;
                pick -= sources[si].weight;
            }
            auto& s = sources[si];
            std::uniform_int_distribution<int64_t> dist(0, s.total - 1);
            int64_t op = dist(rng);
            for (auto& r : s.ranges) {
                int64_t len = r.second - r.first;
                if (op < len) return {si, r.first + op};
                op -= len;
            }
            return {si, s.ranges.back().first};
        };
        torch::manual_seed(seed);
        bool old_training = model.training;
        model.training = args.has("dropout") ? args.b("dropout", true) : !args.has("no-dropout");
        eval_now(opt.step);
        opt.zero_grad(model.W);
        bool graph_requested = args.has("cuda-graph") && args.b("cuda-graph", true);
        bool graph_active = false;
#ifdef BITFIRST_CUDA_GRAPH
        std::unique_ptr<at::cuda::CUDAGraph> cuda_graph;
        std::optional<c10::cuda::CUDAStream> graph_stream;
        Tensor graph_inp, graph_tgt, graph_main_loss, graph_aux_loss;
        double graph_build_sec = 0.0;
        int64_t graph_replay_count = 0;
#endif
        auto graph_forward_backward = [&](const Tensor& ginp, const Tensor& gtgt,
                                          Tensor& gmain, Tensor& gaux) {
            AutoCast ac(use_amp, amp_scalar);
            Tensor aux_logits;
            auto out_full = model.forward_components(ginp, gtgt, Tensor(), Tensor(),
                                                     &aux_logits, nullptr);
            auto lf = out_full.first.to(torch::kFloat32);
            auto yf = gtgt.to(torch::kFloat32);
            auto maxv = torch::maximum(lf, torch::zeros_like(lf));
            auto bce = maxv - lf * yf + torch::log1p(torch::exp(-lf.abs()));
            auto main_loss = bce.mean();
            gmain = main_loss;
            auto loss = main_loss;
            gaux = Tensor();
            if (aux_logits.defined() && aux_weight > 0.0f) {
                auto ah = aux_logits.to(torch::kFloat32)
                              .reshape({batch, seq, V74_THOUGHT_HORIZONS, 8});
                const int offsets[V74_THOUGHT_HORIZONS] = {0, 1, 2, 3};
                Tensor sum_loss;
                int used = 0;
                for (int k = 0; k < V74_THOUGHT_HORIZONS; ++k) {
                    int off = offsets[k];
                    if (seq <= off) continue;
                    int64_t L = seq - off;
                    auto al = ah.slice(1, 0, L).select(2, k);
                    auto yt = gtgt.slice(1, off, seq).to(torch::kFloat32);
                    auto amv = torch::maximum(al, torch::zeros_like(al));
                    auto abce = amv - al * yt + torch::log1p(torch::exp(-al.abs()));
                    auto aloss = abce.mean();
                    sum_loss = used == 0 ? aloss : sum_loss + aloss;
                    ++used;
                }
                if (used > 0) {
                    auto aux_loss = sum_loss / (float)used;
                    gaux = aux_loss;
                    loss = loss + aux_weight * aux_loss;
                }
            }
            opt.zero_grad(model.W);
            loss.backward();
        };
#ifdef BITFIRST_CUDA_GRAPH
        if (graph_requested) {
            string why;
            if (!dev.is_cuda()) why = "not-cuda";
            else if (scope != "expand") why = "scope-not-expand";
            else if (model.fast_bf16) why = "fast-bf16";
            else if (model.training) why = "dropout-enabled";
            else if (prefetch || concept_writes_per_step > 0)
                why = "concept-writes-dynamic";
            if (!why.empty()) {
                std::cout << "V74_GRAPH_DISABLED reason=" << why << "\n" << std::flush;
                graph_requested = false;
            }
        }
        if (graph_requested) {
            double gb0 = now_s();
            try {
                graph_inp = torch::zeros({batch, seq, 8},
                    torch::TensorOptions().dtype(torch::kFloat32).device(dev));
                graph_tgt = torch::zeros({batch, seq, 8},
                    torch::TensorOptions().dtype(torch::kFloat32).device(dev));
                graph_stream.emplace(c10::cuda::getStreamFromPool(false, dev.index()));
                int64_t warm = args.i("graph-warmup", 2);
                if (warm < 0) warm = 0;
                if (warm > 5) warm = 5;
                {
                    c10::cuda::CUDAStreamGuard sg(*graph_stream);
                    c10::cuda::getCurrentCUDAStream().synchronize();
                    opt.zero_grad(model.W);
                    for (int64_t wi = 0; wi < warm; ++wi) {
                        graph_forward_backward(graph_inp, graph_tgt,
                                               graph_main_loss, graph_aux_loss);
                    }
                    opt.zero_grad(model.W);
                    graph_stream->synchronize();
                    graph_main_loss = Tensor();
                    graph_aux_loss = Tensor();
                    c10::cuda::CUDACachingAllocator::emptyCache();
                    cuda_graph = std::make_unique<at::cuda::CUDAGraph>();
                    bool started = false;
                    try {
                        cuda_graph->capture_begin();
                        started = true;
                        graph_forward_backward(graph_inp, graph_tgt,
                                               graph_main_loss, graph_aux_loss);
                        cuda_graph->capture_end();
                        started = false;
                    } catch (...) {
                        if (started) {
                            try { cuda_graph->capture_end_pre(); } catch (...) {}
                        }
                        throw;
                    }
                    graph_stream->synchronize();
                }
                graph_active = true;
                graph_build_sec = now_s() - gb0;
                std::cout << "V74_GRAPH_READY batch=" << batch << " seq=" << seq
                          << " warmup=" << warm << " build_sec=" << graph_build_sec
                          << "\n" << std::flush;
            } catch (const std::exception& e) {
                graph_active = false;
                graph_inp = Tensor(); graph_tgt = Tensor();
                graph_main_loss = Tensor(); graph_aux_loss = Tensor();
                if (cuda_graph) { cuda_graph->reset(); cuda_graph.reset(); }
                graph_stream.reset();
                model.clear_bf16_cache();
                c10::cuda::getCurrentCUDAStream().synchronize();
                std::cout << "V74_GRAPH_CAPTURE_FAILED err=" << e.what()
                          << " fallback=eager\n" << std::flush;
            }
        }
#else
        if (graph_requested) {
            std::cout << "V74_GRAPH_DISABLED reason=compiled-without-cuda-graph\n"
                      << std::flush;
            graph_requested = false;
        }
#endif
        std::cout << std::setprecision(8);
        t0 = now_s();
        for (int64_t step = 1;; ++step) {
            if (single_epoch) {
                if (epoch_pos + (size_t)batch > epoch_pool.size()) break;
            } else {
                if (!time_mode && step > steps) break;
                if (time_mode && step > 1 && (now_s() - t0) >= duration) break;
            }
            float cur_lr = lr;
            if (lr_schedule == "cosine") {
                int64_t si = opt.step;
                if (warmup_steps > 0 && si < warmup_steps) {
                    cur_lr = lr * (float)(si + 1) / (float)warmup_steps;
                } else {
                    double prog = 0.0;
                    if (planned_steps > 0)
                        prog = (double)(si - warmup_steps) /
                               (double)std::max<int64_t>(1, planned_steps - warmup_steps - 1);
                    else if (time_mode && duration > 0.0)
                        prog = (now_s() - t0) / duration;
                    prog = std::max(0.0, std::min(1.0, prog));
                    float min_lr = lr * min_lr_ratio;
                    cur_lr = min_lr + 0.5f * (lr - min_lr) *
                        (1.0f + (float)std::cos(3.14159265358979323846 * prog));
                }
                opt.lr = cur_lr;
            }
            if (prefetch) {
                int64_t ccount = 0;
                vector<float> crow;
                if (prefetch->pop(ccount, crow)) {
                    int64_t w = model.concept_field_apply_rows(ccount, crow);
                    concept_written += w;
                }
            }
            vector<float> iv((size_t)batch * (size_t)seq * 8);
            vector<float> tv((size_t)batch * (size_t)seq * 8);
            for (int64_t bi = 0; bi < batch; ++bi) {
                auto sr = sample_ref();
                const auto& craw = sources[sr.first].raw;
                int64_t off = sr.second;
                vector<uint8_t> seg(craw.begin() + off,
                                    craw.begin() + off + seq + 1);
                vector<float> siv, stv;
                raw_to_bit_pair(seg, 1, (int)seq, siv, stv);
                std::copy(siv.begin(), siv.end(), iv.begin() + (size_t)bi * (size_t)seq * 8);
                std::copy(stv.begin(), stv.end(), tv.begin() + (size_t)bi * (size_t)seq * 8);
            }
            double loss_bpb = 0.0, aux_loss_val = -1.0;
            double prof_fwd = 0.0, prof_loss = 0.0, prof_bwd = 0.0, prof_opt = 0.0;
#ifdef BITFIRST_CUDA_GRAPH
            if (graph_active) {
                auto opts = torch::TensorOptions().dtype(torch::kFloat32);
                double pt0 = profile_train ? now_s() : 0.0;
                auto host_inp = torch::from_blob(
                    iv.data(), {batch, seq, 8}, opts);
                auto host_tgt = torch::from_blob(
                    tv.data(), {batch, seq, 8}, opts);
                graph_inp.copy_(host_inp);
                graph_tgt.copy_(host_tgt);
                cuda_graph->replay();
                loss_bpb = graph_main_loss.to(torch::kCPU, torch::kFloat32)
                               .item<double>() * 8.0 / std::log(2.0);
                if (graph_aux_loss.defined())
                    aux_loss_val = graph_aux_loss.to(torch::kCPU, torch::kFloat32)
                                       .item<double>();
                if (profile_train) prof_fwd = now_s() - pt0;
                ++graph_replay_count;
            } else
#endif
            {
                auto opts = torch::TensorOptions().dtype(torch::kFloat32);
                auto inp = torch::from_blob(iv.data(), {batch, seq, 8}, opts).clone().to(dev);
                auto tgt = torch::from_blob(tv.data(), {batch, seq, 8}, opts).clone().to(dev);
                {
                    AutoCast ac(use_amp, amp_scalar);
                    Tensor aux_logits;
                    double pt0 = profile_train ? now_s() : 0.0;
                    auto out_full = model.forward_components(inp, tgt, Tensor(), Tensor(),
                                                             &aux_logits, nullptr);
                    if (profile_train) {
                        prof_fwd = now_s() - pt0;
                        pt0 = now_s();
                    }
                    auto lf = out_full.first.to(torch::kFloat32);
                    auto yf = tgt.to(torch::kFloat32);
                    auto maxv = torch::maximum(lf, torch::zeros_like(lf));
                    auto bce = maxv - lf * yf + torch::log1p(torch::exp(-lf.abs()));
                    auto main_loss = bce.mean();
                    auto loss = main_loss;
                    loss_bpb = main_loss.item<double>() * 8.0 / std::log(2.0);
                    if (aux_logits.defined() && aux_weight > 0.0f) {
                        auto ah = aux_logits.to(torch::kFloat32)
                                      .reshape({batch, seq, V74_THOUGHT_HORIZONS, 8});
                        const int offsets[V74_THOUGHT_HORIZONS] = {0, 1, 2, 3};
                        Tensor sum_loss;
                        int used = 0;
                        for (int k = 0; k < V74_THOUGHT_HORIZONS; ++k) {
                            int off = offsets[k];
                            if (seq <= off) continue;
                            int64_t L = seq - off;
                            auto al = ah.slice(1, 0, L).select(2, k);
                            auto yt = tgt.slice(1, off, seq).to(torch::kFloat32);
                            auto amv = torch::maximum(al, torch::zeros_like(al));
                            auto abce = amv - al * yt + torch::log1p(torch::exp(-al.abs()));
                            auto aloss = abce.mean();
                            sum_loss = used == 0 ? aloss : sum_loss + aloss;
                            ++used;
                        }
                        if (used > 0) {
                            auto aux_loss = sum_loss / (float)used;
                            aux_loss_val = aux_loss.item<double>();
                            loss = loss + aux_weight * aux_loss;
                        }
                    }
                    if (profile_train) {
                        prof_loss = now_s() - pt0;
                        pt0 = now_s();
                    }
                    opt.zero_grad(model.W);
                    loss.backward();
                    if (profile_train) {
                        prof_bwd = now_s() - pt0;
                        pt0 = now_s();
                    }
                }
            }
            double pto = profile_train ? now_s() : 0.0;
            double gnorm = opt.update(model.W, grad_clip);
            if (profile_train) prof_opt = now_s() - pto;
            model.clear_bf16_cache();
            if (use_ema) {
                torch::NoGradGuard ng;
                float d = std::min(ema_decay,
                                   (1.0f + (float)opt.step) / (10.0f + (float)opt.step));
                for (auto& k : train_keys) {
                    auto& e = ema[k];
                    e.mul_(d).add_(model.W.at(k).detach(), 1.0f - d);
                }
            }
            double elapsed = now_s() - t0;
            bool stop = single_epoch ? (epoch_pos + (size_t)batch > epoch_pool.size())
                                     : (time_mode ? (elapsed >= duration) : (step >= steps));
            if (step == 1 || stop || (log_every > 0 && step % log_every == 0)) {
                std::cout << "V74_TRAIN step=" << opt.step
                          << " loss_bpb=" << loss_bpb;
                if (aux_loss_val >= 0.0)
                    std::cout << " aux_loss=" << aux_loss_val;
                std::cout << " lr=" << (opt.lr)
                          << " grad_norm=" << gnorm
                          << " elapsed=" << elapsed;
                if (profile_train)
                    std::cout << " fwd=" << prof_fwd << " loss=" << prof_loss
                              << " bwd=" << prof_bwd << " opt=" << prof_opt;
                std::cout << "\n" << std::flush;
            }
            if (eval_every > 0 && step % eval_every == 0) eval_now(opt.step);
            if (save_every > 0 && step % save_every == 0) {
                save_v74_raw(out, model, &opt);
                std::cout << "V74_TRAIN_SAVED step=" << opt.step << " saved=" << out << "\n" << std::flush;
            }
            if (stop || early_stop) break;
        }
#ifdef BITFIRST_CUDA_GRAPH
        if (graph_active) {
            c10::cuda::getCurrentCUDAStream().synchronize();
            graph_inp = Tensor(); graph_tgt = Tensor();
            graph_main_loss = Tensor(); graph_aux_loss = Tensor();
            if (cuda_graph) { cuda_graph->reset(); cuda_graph.reset(); }
            graph_stream.reset();
            model.clear_bf16_cache();
            std::cout << "V74_GRAPH_DONE replays=" << graph_replay_count << "\n"
                      << std::flush;
        }
#endif
        if (prefetch) prefetch->finish();
        model.training = false;
        double final_val = eval_now(opt.step);
        if (!no_save) save_v74_raw(out, model, &opt);
        if (!manifest_path.empty())
            write_manifest(manifest_path, out, opt.step, final_val, best_val);
        if (use_ema && !ema_out.empty()) {
            swap_to_ema();
            save_v74_raw(ema_out, model, nullptr);
            if (!manifest_path.empty())
                write_manifest(ema_out + ".json", ema_out, opt.step, last_ema_val, best_val);
            restore_from_ema();
        }
        model.training = old_training;
        if (model.cfg.fusion.concept_field_units > 0 &&
            (model.has("fusion.concept_field.write_cursor") ||
             model.has("fusion.param_field.write_cursor"))) {
            int64_t ccur = model.concept_field_cursor();
            std::cout << "V74_TRAIN_CONCEPTS written=" << concept_written
                      << " cursor=" << ccur
                      << " capacity=" << model.cfg.fusion.concept_field_units
                      << " param_backed=" << model.cfg.fusion.concept_field_param_backed
                      << " free=" << (model.cfg.fusion.concept_field_units - ccur)
                      << "\n";
        }
        std::cout << "V74_TRAIN_DONE opt_step=" << opt.step
                  << " params=" << v74_param_count(model.W)
                  << " final_val_bpb=" << final_val;
        if (use_ema) std::cout << " final_ema_bpb=" << last_ema_val;
        std::cout << " best_val_bpb=" << (val_raw.empty() ? -1.0 : best_val)
                  << " best_val_step=" << best_step
                  << " best_val_kind=" << best_kind
                  << " epoch_offsets=" << epoch_pool.size()
                  << " epoch_consumed=" << epoch_pos
                  << " saved=" << out;
        if (!best_out.empty()) std::cout << " best_out=" << best_out;
        if (use_ema && !ema_out.empty()) std::cout << " ema_out=" << ema_out;
        if (!manifest_path.empty()) std::cout << " manifest=" << manifest_path;
        std::cout << "\n";
        return 0;
    }
    if (mode == "v74-icl-probe") {
        string pairs_path = args.get("pairs", args.get("sdft-pairs", ""));
        if (pairs_path.empty())
            throw std::runtime_error("v74-icl-probe requires --pairs path.pairs");
        auto praw = v74_read_file_bytes(pairs_path);
        int64_t skipped_pairs = 0;
        auto pairs = v74_load_sdft_pairs(praw, &skipped_pairs);
        if (pairs.empty())
            throw std::runtime_error("v74-icl-probe: no valid pairs");
        int64_t limit = args.i("limit", 16);
        limit = std::max<int64_t>(1, std::min<int64_t>(limit, (int64_t)pairs.size()));
        int64_t max_ans = args.i("max-answer-bytes", 96);
        if (max_ans < 2) max_ans = 2;
        string style = args.get("sdft-teacher-style", "incontext");
        if (style != "paper" && style != "incontext")
            throw std::runtime_error("v74-icl-probe: --sdft-teacher-style must be paper|incontext");
        auto nearest = v74_icl_nearest_demos(pairs);
        auto eval_pa = [&](const vector<uint8_t>& prompt,
                           const vector<uint8_t>& answer) -> std::pair<double, double> {
            int64_t C = std::min<int64_t>((int64_t)answer.size(), max_ans);
            if (C <= 0 || prompt.empty()) return {-1.0, 0.0};
            vector<uint8_t> seq = prompt;
            seq.insert(seq.end(), answer.begin(), answer.begin() + C);
            int64_t P = (int64_t)prompt.size();
            int64_t T = (int64_t)seq.size() - 1;
            if (T < 1) return {-1.0, 0.0};
            vector<float> iv, tv;
            raw_to_bit_pair(seq, 1, (int)T, iv, tv);
            auto inp = float_vec_tensor(iv, 1, (int)T, dev);
            auto tgt = float_vec_tensor(tv, 1, (int)T, dev);
            torch::NoGradGuard ng;
            bool old = model.training;
            model.training = false;
            auto out = model.forward_components(inp, tgt, Tensor(), Tensor());
            model.training = old;
            auto logits = out.first.to(torch::kFloat32)
                                   .slice(1, P - 1, P - 1 + C);
            auto y = tgt.slice(1, P - 1, P - 1 + C).to(torch::kFloat32);
            auto mv = torch::maximum(logits, torch::zeros_like(logits));
            auto bce = mv - logits * y + torch::log1p(torch::exp(-logits.abs()));
            double nats = bce.sum().item<double>();
            double bpb = nats / ((double)C * std::log(2.0));
            auto lc = logits.to(torch::kCPU, torch::kFloat32).contiguous();
            const float* lp = lc.data_ptr<float>();
            int64_t correct = 0;
            for (int64_t j = 0; j < C; ++j) {
                int pred = 0;
                for (int b = 0; b < 8; ++b)
                    pred = (pred << 1) | (lp[(size_t)j * 8 + b] > 0.0f ? 1 : 0);
                if (pred == (int)answer[(size_t)j]) ++correct;
            }
            return {bpb, (double)correct / (double)C};
        };
        double s_bpb = 0, self_bpb = 0, demo_bpb = 0, shuf_bpb = 0, dist_bpb = 0;
        double s_acc = 0, self_acc = 0, demo_acc = 0, shuf_acc = 0, dist_acc = 0;
        size_t n = pairs.size();
        for (int64_t i = 0; i < limit; ++i) {
            const auto& rec = pairs[(size_t)i];
            vector<uint8_t> ans(rec.demo.begin(), rec.demo.end());
            vector<uint8_t> sp = v74_sdft_student_prompt(rec);
            vector<uint8_t> tp_self = v74_sdft_teacher_prompt(rec, style, nullptr);
            size_t di = nearest[(size_t)i];
            if (n > 1 && di == (size_t)i) di = ((size_t)i + 1) % n;
            size_t si = ((size_t)i + 1) % n;
            if (n > 1 && si == (size_t)i) si = ((size_t)i + 2) % n;
            if (n > 1 && si == di) si = (si + 1) % n;
            if (n > 1 && si == (size_t)i) si = ((size_t)i + 1) % n;
            size_t xi = ((size_t)i + n / 2) % n;
            if (n > 1 && (xi == (size_t)i || xi == di)) xi = (xi + 1) % n;
            if (n > 2 && xi == (size_t)i) xi = ((size_t)i + 2) % n;
            vector<uint8_t> tp_demo = v74_sdft_teacher_prompt(rec, style, &pairs[di]);
            vector<uint8_t> tp_shuf = v74_sdft_teacher_prompt(rec, style, &pairs[si]);
            vector<uint8_t> tp_dist = v74_sdft_teacher_prompt(rec, style, &pairs[xi]);
            auto rs = eval_pa(sp, ans);
            auto rself = eval_pa(tp_self, ans);
            auto rdemo = eval_pa(tp_demo, ans);
            auto rshuf = eval_pa(tp_shuf, ans);
            auto rdist = eval_pa(tp_dist, ans);
            s_bpb += rs.first; s_acc += rs.second;
            self_bpb += rself.first; self_acc += rself.second;
            demo_bpb += rdemo.first; demo_acc += rdemo.second;
            shuf_bpb += rshuf.first; shuf_acc += rshuf.second;
            dist_bpb += rdist.first; dist_acc += rdist.second;
        }
        double inv = 1.0 / (double)limit;
        s_bpb *= inv; self_bpb *= inv; demo_bpb *= inv; shuf_bpb *= inv; dist_bpb *= inv;
        s_acc *= inv; self_acc *= inv; demo_acc *= inv; shuf_acc *= inv; dist_acc *= inv;
        std::cout << std::setprecision(8)
                  << "V74_ICL_PROBE pairs=" << pairs_path
                  << " skipped=" << skipped_pairs
                  << " records=" << limit
                  << " style=" << style
                  << " icl_bridge=" << model.cfg.fusion.deep_expand_icl_bridge
                  << " student_bpb=" << s_bpb
                  << " self_bpb=" << self_bpb
                  << " demo_bpb=" << demo_bpb
                  << " shuffled_bpb=" << shuf_bpb
                  << " distractor_bpb=" << dist_bpb
                  << " demo_leverage=" << (s_bpb - demo_bpb)
                  << " shuffle_margin=" << (shuf_bpb - demo_bpb)
                  << " distractor_margin=" << (dist_bpb - demo_bpb)
                  << " student_acc=" << s_acc
                  << " self_acc=" << self_acc
                  << " demo_acc=" << demo_acc
                  << " shuffled_acc=" << shuf_acc
                  << " distractor_acc=" << dist_acc
                  << " demo_acc_gain=" << (demo_acc - s_acc)
                  << " positive_demo_margin=" <<
                        ((s_bpb - demo_bpb) > 0.0 && (shuf_bpb - demo_bpb) > 0.0 ? 1 : 0)
                  << "\n";
        return 0;
    }
    if (mode == "v74-soup") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-soup requires --out path.raw");
        string other_path = args.get("other", args.get("student", ""));
        if (other_path.empty())
            throw std::runtime_error("v74-soup requires --other path.raw");
        auto other = load_v74_any(other_path, dev);
        if (encode_v74_cfg(model.cfg) != encode_v74_cfg(other.cfg))
            throw std::runtime_error("v74-soup: config mismatch between checkpoints");
        bool blend_concept = !(args.has("no-blend-concept") ||
                               args.b("no-blend-concept", false));
        vector<string> blend_keys;
        for (auto& kv : model.W) {
            const string& k = kv.first;
            if (k.rfind("__", 0) == 0 || v74_is_buffer_key(k)) continue;
            if (!blend_concept && k == "definition_lexicon.member_keys") continue;
            auto it = other.W.find(k);
            if (it == other.W.end()) continue;
            if (kv.second.sizes() != it->second.sizes()) continue;
            if (!kv.second.is_floating_point() || !it->second.is_floating_point()) continue;
            blend_keys.push_back(k);
        }
        string val_path = args.get("val-raw", "");
        vector<uint8_t> val_raw;
        int64_t eval_len = 0, eval_off = args.i("eval-offset", 0);
        vector<int64_t> eval_offsets;
        int64_t eval_slices = args.i("eval-slices", 1);
        if (eval_slices < 1) eval_slices = 1;
        if (!val_path.empty()) {
            val_raw = v74_read_file_bytes(val_path);
            eval_len = args.i("eval-len", std::min<int64_t>(1024, (int64_t)val_raw.size() - 1));
            if (eval_len < 2 || eval_off < 0 ||
                eval_off + eval_len > (int64_t)val_raw.size())
                throw std::runtime_error("v74-soup: invalid --val-raw slice");
            int64_t max_off = (int64_t)val_raw.size() - eval_len;
            if (eval_slices <= 1) eval_offsets.push_back(eval_off);
            else for (int64_t i = 0; i < eval_slices; ++i)
                eval_offsets.push_back(eval_off + (max_off - eval_off) * i / (eval_slices - 1));
        }
        string retain_path = args.get("retain-raw", "");
        vector<uint8_t> retain_raw;
        int64_t retain_len = 0, retain_off = args.i("retain-offset", 0);
        vector<int64_t> retain_offsets;
        int64_t retain_slices = args.i("retain-slices", eval_slices);
        if (retain_slices < 1) retain_slices = 1;
        if (!retain_path.empty()) {
            retain_raw = v74_read_file_bytes(retain_path);
            retain_len = args.i("retain-len", std::min<int64_t>(1024, (int64_t)retain_raw.size() - 1));
            if (retain_len < 2 || retain_off < 0 ||
                retain_off + retain_len > (int64_t)retain_raw.size())
                throw std::runtime_error("v74-soup: invalid --retain-raw slice");
            int64_t max_off = (int64_t)retain_raw.size() - retain_len;
            if (retain_slices <= 1) retain_offsets.push_back(retain_off);
            else for (int64_t i = 0; i < retain_slices; ++i)
                retain_offsets.push_back(retain_off + (max_off - retain_off) * i / (retain_slices - 1));
        }
        auto eval_raw_offsets = [&](const vector<uint8_t>& raw,
                                    const vector<int64_t>& offs,
                                    int64_t len) -> double {
            if (raw.empty() || offs.empty()) return -1.0;
            double s = 0.0;
            for (int64_t off : offs)
                s += v74_eval_raw_slice(model, raw, off, len, dev);
            return s / (double)offs.size();
        };
        std::map<string, Tensor> base_ref;
        for (auto& kv : model.W) base_ref[kv.first] = kv.second;
        auto apply_alpha = [&](double a) {
            float f = (float)a;
            for (auto& kv : base_ref) {
                auto it = other.W.find(kv.first);
                bool can = it != other.W.end();
                if (can) {
                    bool in_keys = false;
                    for (const auto& k : blend_keys) if (k == kv.first) { in_keys = true; break; }
                    can = in_keys;
                }
                if (can) {
                    model.W[kv.first] = kv.second * (1.0f - f) +
                                        it->second.to(kv.second.device()) * f;
                } else {
                    model.W[kv.first] = kv.second;
                }
            }
        };
        string grid = args.get("grid", "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1");
        double retain_tol = args.f("retain-tolerance", 0.005f);
        double base_val = -1.0, base_retain = -1.0;
        double best_alpha = 0.0, best_val = 1e9, best_retain = -1.0;
        bool have_best = false;
        std::stringstream gs(grid);
        string tok;
        struct SoupRow { double a, val, retain; };
        vector<SoupRow> rows;
        while (std::getline(gs, tok, ',')) {
            if (tok.empty()) continue;
            double a = 0.0;
            try { a = std::stod(tok); } catch (...) { continue; }
            if (a < 0.0 || a > 1.0) continue;
            apply_alpha(a);
            double vb = eval_raw_offsets(val_raw, eval_offsets, eval_len);
            double rb = eval_raw_offsets(retain_raw, retain_offsets, retain_len);
            rows.push_back({a, vb, rb});
            std::cout << std::setprecision(8) << "V74_SOUP alpha=" << a
                      << " val_bpb=" << vb << " retain_bpb=" << rb << "\n" << std::flush;
            if (rows.size() == 1 || a == 0.0) {
                if (a == 0.0 || rows.size() == 1) {
                    base_val = vb; base_retain = rb;
                }
            }
        }
        if (rows.empty()) throw std::runtime_error("v74-soup: empty grid");
        // Base metrics are the alpha=0 row if present, else first row.
        base_val = rows[0].val; base_retain = rows[0].retain;
        for (auto& r : rows) if (r.a == 0.0) { base_val = r.val; base_retain = r.retain; break; }
        bool have_retain = base_retain >= 0.0;
        // Pareto selection: lowest val subject to retain <= base_retain + tol.
        for (auto& r : rows) {
            if (r.val < 0.0) continue;
            bool ret_ok = !have_retain || r.retain <= base_retain + retain_tol + 1e-9;
            if (!ret_ok) continue;
            if (!have_best || r.val < best_val - 1e-12) {
                have_best = true; best_alpha = r.a;
                best_val = r.val; best_retain = r.retain;
            }
        }
        if (!have_best) {
            // Fallback: weighted objective val + 0.5*retain, else first row.
            double best_score = 1e30;
            for (auto& r : rows) {
                if (r.val < 0.0) continue;
                double score = r.val + (have_retain ? 0.5 * r.retain : 0.0);
                if (score < best_score) {
                    best_score = score; best_alpha = r.a;
                    best_val = r.val; best_retain = r.retain; have_best = true;
                }
            }
        }
        apply_alpha(best_alpha);
        model.opt.clear();
        save_v74_raw(out, model, nullptr);
        std::cout << "V74_SOUP_DONE selected_alpha=" << best_alpha
                  << " val_bpb=" << best_val
                  << " retain_bpb=" << best_retain
                  << " base_val_bpb=" << base_val
                  << " base_retain_bpb=" << base_retain
                  << " val_gain=" << (base_val - best_val)
                  << " retain_delta=" << (have_retain ? (base_retain - best_retain) : 0.0)
                  << " blend_keys=" << blend_keys.size()
                  << " saved=" << out << "\n";
        return 0;
    }
    if (mode == "v74-sdft-train") {
        string out = args.get("out", "");
        if (out.empty())
            throw std::runtime_error("v74-sdft-train requires --out path.raw");
        string pairs_path = args.get("pairs", args.get("sdft-pairs", ""));
        if (pairs_path.empty())
            throw std::runtime_error("v74-sdft-train requires --pairs path.pairs");
        auto praw = v74_read_file_bytes(pairs_path);
        int64_t skipped_pairs = 0;
        auto pairs = v74_load_sdft_pairs(praw, &skipped_pairs);
        if (pairs.empty())
            throw std::runtime_error("v74-sdft-train: no valid query/demo pairs");
        int64_t max_new = args.i("sdft-max-new", args.i("max-new", 24));
        if (max_new < 2 || max_new > 256)
            throw std::runtime_error("v74-sdft-train: --sdft-max-new must be 2..256");
        int64_t skip_bytes = args.i("sdft-skip-bytes", args.i("skip-bytes", 2));
        if (skip_bytes < 0 || skip_bytes >= max_new)
            throw std::runtime_error("v74-sdft-train: --sdft-skip-bytes must be 0..<max-new");
        float rollout_temp = args.f("sdft-rollout-temp", 1.0f);
        if (rollout_temp <= 0.0f)
            throw std::runtime_error("v74-sdft-train: rollout temperature must be >0");
        string teacher_style = args.get("sdft-teacher-style", "incontext");
        if (teacher_style != "paper" && teacher_style != "incontext")
            throw std::runtime_error("v74-sdft-train: --sdft-teacher-style must be paper|incontext");
        string demo_mode = args.get("sdft-demo-mode", "retrieved");
        if (demo_mode != "self" && demo_mode != "retrieved" &&
            demo_mode != "shuffled" && demo_mode != "distractor" &&
            demo_mode != "random")
            throw std::runtime_error("v74-sdft-train: --sdft-demo-mode must be self|retrieved|shuffled|distractor|random");
        bool stop_newline = args.has("sdft-stop-newline") ?
                            args.b("sdft-stop-newline", true) : false;
        float anchor_weight = args.f("sdft-anchor-weight", 0.0f);
        if (anchor_weight < 0.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-anchor-weight must be >=0");
        float replay_ratio = args.f("sdft-replay-ratio", 0.0f);
        if (replay_ratio < 0.0f || replay_ratio > 1.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-replay-ratio must be 0..1");
        int64_t replay_memory = args.i("sdft-replay-memory", 64);
        if (replay_memory < 0)
            throw std::runtime_error("v74-sdft-train: --sdft-replay-memory must be >=0");
        int64_t episodic_concept_writes = args.i("sdft-episodic-concept-writes", 0);
        if (episodic_concept_writes < 0)
            throw std::runtime_error("v74-sdft-train: --sdft-episodic-concept-writes must be >=0");
        if (episodic_concept_writes > 0 && model.cfg.fusion.concept_field_units <= 0)
            throw std::runtime_error("v74-sdft-train: episodic concept writes require concept field");
        float teacher_alpha = args.f("sdft-teacher-alpha", 0.01f);
        if (teacher_alpha < 0.0f || teacher_alpha > 1.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-teacher-alpha must be 0..1");
        string kl_mode = args.get("sdft-kl", "forward");
        if (kl_mode != "forward" && kl_mode != "reverse" && kl_mode != "js")
            throw std::runtime_error("v74-sdft-train: --sdft-kl must be forward|reverse|js");
        float kl_alpha = args.f("sdft-js-alpha", 0.5f);
        kl_alpha = std::max(0.01f, std::min(0.99f, kl_alpha));
        float logit_temp = args.f("sdft-logit-temp", 1.0f);
        if (logit_temp <= 0.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-logit-temp must be >0");
        int64_t seed = args.i("seed", 7442);
        int64_t batch = args.i("batch", 1);
        if (batch < 1) throw std::runtime_error("v74-sdft-train: --batch must be >=1");
        int64_t steps = args.i("steps", 0);
        double duration = args.f("duration-seconds", 0.0);
        bool time_mode = duration > 0.0;
        bool single_epoch = args.has("single-epoch");
        if (!single_epoch && !time_mode && steps <= 0)
            throw std::runtime_error("v74-sdft-train: --steps must be >0 or set --duration-seconds");
        int64_t curriculum_stages = args.i("curriculum-stages", 1);
        if (curriculum_stages < 1) curriculum_stages = 1;
        if (params > 500000000LL)
            throw std::runtime_error("v74-sdft-train: parameter budget exceeded (>500M)");
        string scope = args.get("train-scope", "all");
        if (scope != "expand" && scope != "all")
            throw std::runtime_error("v74-sdft-train: --train-scope must be expand|all");
        if (scope == "expand" && model.cfg.fusion.deep_expand_blocks <= 0)
            throw std::runtime_error("v74-sdft-train: no expansion blocks for expand scope");
        int64_t trainable = 0;
        vector<string> train_keys;
        for (auto& kv : model.W) {
            const string& k = kv.first;
            bool is_param = k.rfind("__", 0) != 0 && !v74_is_buffer_key(k);
            bool tr = is_param &&
                      (scope == "all" ||
                       (scope == "expand" && v74_is_expand_key(k)));
            kv.second.requires_grad_(tr);
            if (tr) { trainable += kv.second.numel(); train_keys.push_back(k); }
        }
        if (trainable <= 0)
            throw std::runtime_error("v74-sdft-train: no trainable parameters selected");
        float lr = args.f("lr", 1e-5f);
        float wd = args.f("weight-decay", args.f("wd", 0.0f));
        float grad_clip = args.f("grad-clip", 1.0f);
        float aux_weight = args.f("aux-weight", 0.0f);
        if (aux_weight < 0.0f)
            throw std::runtime_error("v74-sdft-train: --aux-weight must be >=0");
        float internal_weight = args.f("sdft-internal-weight", 0.1f);
        if (internal_weight < 0.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-internal-weight must be >=0");
        if (internal_weight > 0.0f && model.cfg.fusion.deep_expand_sdft_bridge == 0)
            throw std::runtime_error("v74-sdft-train: --sdft-internal-weight requires v74-add-sdft-bridge");
        float ce_weight = args.f("sdft-ce-weight", 0.0f);
        if (ce_weight < 0.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-ce-weight must be >=0");
        float icl_ce_weight = args.f("sdft-icl-ce-weight", 0.0f);
        if (icl_ce_weight < 0.0f)
            throw std::runtime_error("v74-sdft-train: --sdft-icl-ce-weight must be >=0");
        if (icl_ce_weight > 0.0f && demo_mode == "self")
            throw std::runtime_error("v74-sdft-train: --sdft-icl-ce-weight requires a non-self demonstration mode");
        int64_t icl_max_answer = args.i("sdft-icl-max-answer", 96);
        if (icl_max_answer < 2)
            throw std::runtime_error("v74-sdft-train: --sdft-icl-max-answer must be >=2");
        int64_t icl_ce_every = args.i("sdft-icl-ce-every", 1);
        if (icl_ce_every < 1)
            throw std::runtime_error("v74-sdft-train: --sdft-icl-ce-every must be >=1");
        int64_t icl_ce_batch = args.i("sdft-icl-ce-batch", batch);
        if (icl_ce_batch < 0)
            throw std::runtime_error("v74-sdft-train: --sdft-icl-ce-batch must be >=0");
        string lr_schedule = args.get("lr-schedule", "constant");
        if (lr_schedule != "constant" && lr_schedule != "cosine")
            throw std::runtime_error("v74-sdft-train: --lr-schedule must be constant|cosine");
        int64_t warmup_steps = args.i("warmup-steps", 0);
        float min_lr_ratio = args.f("min-lr-ratio", 0.05f);
        if (warmup_steps < 0 || min_lr_ratio < 0.0f || min_lr_ratio > 1.0f)
            throw std::runtime_error("v74-sdft-train: invalid LR schedule parameters");
        int64_t eval_slices = args.i("eval-slices", 1);
        if (eval_slices < 1)
            throw std::runtime_error("v74-sdft-train: --eval-slices must be >=1");
        string teacher_out = args.get("teacher-out", args.get("ema-out", ""));
        int64_t log_every = args.i("log-every", 1);
        int64_t eval_every = args.i("eval-every", 0);
        int64_t save_every = args.i("save-every", 0);
        string best_out = args.get("best-out", "");
        double best_min_delta = args.f("best-min-delta", 0.0);
        string manifest_path = args.get("manifest", "");
        int64_t patience = args.i("early-stop-patience", 0);
        // Concept stream prefetch (same ordered single-consumer path).
        string concept_stream_path = args.get("concept-stream", "");
        int64_t concept_writes_per_step = args.i("concept-writes-per-step", 0);
        vector<string> concept_stream_lines;
        int64_t concept_written = 0;
        std::unique_ptr<V74ConceptPrefetch> prefetch;
        if (concept_writes_per_step < 0)
            throw std::runtime_error("v74-sdft-train: --concept-writes-per-step must be >=0");
        if (!concept_stream_path.empty()) {
            bool has_cf = model.has("fusion.concept_field.word_keys") ||
                          (model.concept_param_backed() &&
                           model.has("fusion.param_field.unit_valid") &&
                           model.has("definition_lexicon.member_keys"));
            if (model.cfg.fusion.concept_field_units <= 0 || !has_cf)
                throw std::runtime_error("v74-sdft-train: --concept-stream requires concept field");
            if (concept_writes_per_step <= 0)
                throw std::runtime_error("v74-sdft-train: --concept-stream requires --concept-writes-per-step >0");
            auto craw = v74_read_file_bytes(concept_stream_path);
            concept_stream_lines = v74_load_text_lines(craw);
            prefetch = std::make_unique<V74ConceptPrefetch>();
            prefetch->start(concept_stream_lines, concept_writes_per_step,
                            model.cfg.fusion.concept_field_dim, 4);
            std::cout << "V74_SDFT_CONCEPT_STREAM path=" << concept_stream_path
                      << " lines=" << concept_stream_lines.size()
                      << " writes_per_step=" << concept_writes_per_step
                      << " capacity=" << model.cfg.fusion.concept_field_units
                      << " threads=bit_hex_byte_prefetch\n";
        } else if (concept_writes_per_step > 0) {
            throw std::runtime_error("v74-sdft-train: --concept-writes-per-step requires --concept-stream");
        }
        // Validation corpora: new-task val + optional retention val.
        string val_path = args.get("val-raw", "");
        vector<uint8_t> val_raw;
        int64_t eval_len = 0, eval_off = args.i("eval-offset", 0);
        vector<int64_t> eval_offsets;
        if (!val_path.empty()) {
            val_raw = v74_read_file_bytes(val_path);
            eval_len = args.i("eval-len", std::min<int64_t>(1024, (int64_t)val_raw.size() - 1));
            if (eval_len < 2 || eval_off < 0 ||
                eval_off + eval_len > (int64_t)val_raw.size())
                throw std::runtime_error("v74-sdft-train: invalid --val-raw slice");
            int64_t max_off = (int64_t)val_raw.size() - eval_len;
            if (eval_slices <= 1) {
                eval_offsets.push_back(eval_off);
            } else {
                for (int64_t i = 0; i < eval_slices; ++i)
                    eval_offsets.push_back(eval_off +
                        (max_off - eval_off) * i / (eval_slices - 1));
            }
        }
        string retain_path = args.get("retain-raw", "");
        vector<uint8_t> retain_raw;
        int64_t retain_len = 0, retain_off = args.i("retain-offset", 0);
        vector<int64_t> retain_offsets;
        int64_t retain_slices = args.i("retain-slices", eval_slices);
        if (retain_slices < 1) retain_slices = 1;
        if (!retain_path.empty()) {
            retain_raw = v74_read_file_bytes(retain_path);
            retain_len = args.i("retain-len", std::min<int64_t>(1024, (int64_t)retain_raw.size() - 1));
            if (retain_len < 2 || retain_off < 0 ||
                retain_off + retain_len > (int64_t)retain_raw.size())
                throw std::runtime_error("v74-sdft-train: invalid --retain-raw slice");
            int64_t max_off = (int64_t)retain_raw.size() - retain_len;
            if (retain_slices <= 1) {
                retain_offsets.push_back(retain_off);
            } else {
                for (int64_t i = 0; i < retain_slices; ++i)
                    retain_offsets.push_back(retain_off +
                        (max_off - retain_off) * i / (retain_slices - 1));
            }
        }
        AdamW opt(lr, wd);
        opt.module_lr_mult = args.f("module-lr-mult", 1.0f);
        opt.thought_lr_mult = args.f("thought-lr-mult", 1.0f);
        opt.field_lr_mult = args.f("field-lr-mult", 1.0f);
        if (!args.has("fresh-optimizer") && model.opt.count("__opt_step")) {
            opt.load_from_map(model.opt, dev);
            std::cout << "V74_SDFT_RESUME opt_step=" << opt.step << "\n";
        }
        double best_val = 1e9;
        int64_t best_step = opt.step;
        string best_kind = "raw";
        double last_teacher_val = -1.0;
        bool early_stop = false;
        int64_t bad_evals = 0;
        vector<size_t> nearest_demos = v74_icl_nearest_demos(pairs);
        // Slow EMA teacher initialized from the same checkpoint.
        std::map<string, Tensor> teacher;
        {
            torch::NoGradGuard ng;
            for (auto& k : train_keys)
                teacher[k] = model.W.at(k).detach().clone();
        }
        std::map<string, Tensor> saved_for_teacher;
        auto swap_to_teacher = [&]() {
            model.clear_bf16_cache();
            saved_for_teacher.clear();
            for (auto& k : train_keys) {
                saved_for_teacher[k] = model.W.at(k);
                model.W[k] = teacher.at(k);
            }
        };
        auto restore_from_teacher = [&]() {
            for (auto& kv : saved_for_teacher) model.W[kv.first] = kv.second;
            model.clear_bf16_cache();
            saved_for_teacher.clear();
        };
        std::map<string, Tensor> anchor;
        std::map<string, Tensor> saved_for_anchor;
        if (anchor_weight > 0.0f) {
            torch::NoGradGuard ng;
            for (auto& k : train_keys)
                anchor[k] = model.W.at(k).detach().clone();
        }
        auto swap_to_anchor = [&]() {
            model.clear_bf16_cache();
            saved_for_anchor.clear();
            for (auto& k : train_keys) {
                saved_for_anchor[k] = model.W.at(k);
                model.W[k] = anchor.at(k);
            }
        };
        auto restore_from_anchor = [&]() {
            for (auto& kv : saved_for_anchor) model.W[kv.first] = kv.second;
            model.clear_bf16_cache();
            saved_for_anchor.clear();
        };
        double t0 = now_s();
        auto write_manifest = [&](const string& mpath, const string& ckpt_path,
                                  int64_t step, double cur_val, double best_val_) {
            if (mpath.empty()) return;
            std::ofstream mf(mpath);
            if (!mf) return;
            mf << "{\n";
            mf << "  \"format\": \"sscf-bitfirst-unified-v5\",\n";
            mf << "  \"mode\": \"v74-sdft-train\",\n";
            mf << "  \"checkpoint\": \"" << ckpt_path << "\",\n";
            mf << "  \"step\": " << step << ",\n";
            mf << "  \"val_bpb\": " << cur_val << ",\n";
            mf << "  \"best_val_bpb\": " << best_val_ << ",\n";
            mf << "  \"best_val_step\": " << best_step << ",\n";
            mf << "  \"best_val_kind\": \"" << best_kind << "\",\n";
            mf << "  \"params\": " << v74_param_count(model.W) << ",\n";
            mf << "  \"trainable_params\": " << trainable << ",\n";
            mf << "  \"pairs\": \"" << pairs_path << "\",\n";
            mf << "  \"pairs_count\": " << pairs.size() << ",\n";
            mf << "  \"skipped_pairs\": " << skipped_pairs << ",\n";
            mf << "  \"sdft_teacher_alpha\": " << teacher_alpha << ",\n";
            mf << "  \"sdft_max_new\": " << max_new << ",\n";
            mf << "  \"sdft_skip_bytes\": " << skip_bytes << ",\n";
            mf << "  \"sdft_rollout_temp\": " << rollout_temp << ",\n";
            mf << "  \"sdft_teacher_style\": \"" << teacher_style << "\",\n";
            mf << "  \"sdft_demo_mode\": \"" << demo_mode << "\",\n";
            mf << "  \"sdft_stop_newline\": " << (stop_newline ? 1 : 0) << ",\n";
            mf << "  \"sdft_anchor_weight\": " << anchor_weight << ",\n";
            mf << "  \"sdft_replay_ratio\": " << replay_ratio << ",\n";
            mf << "  \"sdft_replay_memory\": " << replay_memory << ",\n";
            mf << "  \"sdft_episodic_concept_writes\": " << episodic_concept_writes << ",\n";
            mf << "  \"sdft_kl\": \"" << kl_mode << "\",\n";
            mf << "  \"sdft_js_alpha\": " << kl_alpha << ",\n";
            mf << "  \"sdft_logit_temp\": " << logit_temp << ",\n";
            mf << "  \"sdft_internal_weight\": " << internal_weight << ",\n";
            mf << "  \"sdft_ce_weight\": " << ce_weight << ",\n";
            mf << "  \"sdft_icl_ce_weight\": " << icl_ce_weight << ",\n";
            mf << "  \"sdft_icl_max_answer\": " << icl_max_answer << ",\n";
            mf << "  \"sdft_icl_ce_every\": " << icl_ce_every << ",\n";
            mf << "  \"sdft_icl_ce_batch\": " << icl_ce_batch << ",\n";
            mf << "  \"aux_weight\": " << aux_weight << ",\n";
            mf << "  \"sdft_bridge\": " << model.cfg.fusion.deep_expand_sdft_bridge << ",\n";
            mf << "  \"icl_bridge\": " << model.cfg.fusion.deep_expand_icl_bridge << ",\n";
            mf << "  \"multilevel_parse\": " << model.cfg.fusion.deep_expand_multilevel_parse << ",\n";
            mf << "  \"concept_field_units\": " << model.cfg.fusion.concept_field_units << ",\n";
            mf << "  \"concept_field_dim\": " << model.cfg.fusion.concept_field_dim << ",\n";
            mf << "  \"concept_field_param_backed\": " << model.cfg.fusion.concept_field_param_backed << ",\n";
            mf << "  \"concept_cursor\": " << model.concept_field_cursor() << ",\n";
            mf << "  \"concept_written\": " << concept_written << ",\n";
            mf << "  \"train_scope\": \"" << scope << "\",\n";
            mf << "  \"lr\": " << lr << ",\n";
            mf << "  \"lr_schedule\": \"" << lr_schedule << "\",\n";
            mf << "  \"warmup_steps\": " << warmup_steps << ",\n";
            mf << "  \"min_lr_ratio\": " << min_lr_ratio << ",\n";
            mf << "  \"module_lr_mult\": " << opt.module_lr_mult << ",\n";
            mf << "  \"thought_lr_mult\": " << opt.thought_lr_mult << ",\n";
            mf << "  \"field_lr_mult\": " << opt.field_lr_mult << ",\n";
            mf << "  \"batch\": " << batch << ",\n";
            mf << "  \"seq\": " << max_new << ",\n";
            mf << "  \"seed\": " << seed << ",\n";
            mf << "  \"elapsed_sec\": " << (now_s() - t0) << ",\n";
            mf << "  \"weight_decay\": " << wd << ",\n";
            mf << "  \"eval_slices\": " << eval_slices << "\n}\n";
        };
        auto eval_offsets_raw = [&](const vector<uint8_t>& raw,
                                    const vector<int64_t>& offs,
                                    int64_t len) -> double {
            if (raw.empty() || offs.empty()) return -1.0;
            double sum = 0.0;
            for (int64_t off : offs)
                sum += v74_eval_raw_slice(model, raw, off, len, dev);
            return sum / (double)offs.size();
        };
        auto eval_now = [&](int64_t step) -> double {
            double b_raw = eval_offsets_raw(val_raw, eval_offsets, eval_len);
            double b_teacher = -1.0;
            if (!eval_offsets.empty()) {
                swap_to_teacher();
                b_teacher = eval_offsets_raw(val_raw, eval_offsets, eval_len);
                restore_from_teacher();
            }
            double r_raw = eval_offsets_raw(retain_raw, retain_offsets, retain_len);
            double r_teacher = -1.0;
            if (!retain_offsets.empty()) {
                swap_to_teacher();
                r_teacher = eval_offsets_raw(retain_raw, retain_offsets, retain_len);
                restore_from_teacher();
            }
            last_teacher_val = b_teacher;
            std::cout << std::setprecision(8) << "V74_SDFT_EVAL step=" << step
                      << " val_bpb=" << b_raw;
            if (b_teacher >= 0.0) std::cout << " teacher_bpb=" << b_teacher;
            if (r_raw >= 0.0) std::cout << " retain_bpb=" << r_raw;
            if (r_teacher >= 0.0) std::cout << " retain_teacher_bpb=" << r_teacher;
            std::cout << " slices=" << eval_offsets.size() << "\n" << std::flush;
            if (eval_offsets.empty()) return -1.0;
            bool cand_is_teacher = b_teacher >= 0.0 && b_teacher < b_raw;
            double cand = cand_is_teacher ? b_teacher : b_raw;
            bool improved = false;
            if (step == 0 || best_val > 1e8) {
                best_val = cand; best_step = step;
                best_kind = cand_is_teacher ? "teacher" : "raw";
                bad_evals = 0;
            } else if (cand < best_val - best_min_delta) {
                best_val = cand; best_step = step;
                best_kind = cand_is_teacher ? "teacher" : "raw";
                bad_evals = 0;
                improved = true;
            } else {
                ++bad_evals;
            }
            if (improved && !best_out.empty()) {
                if (cand_is_teacher) {
                    swap_to_teacher();
                    save_v74_raw(best_out, model, nullptr);
                    restore_from_teacher();
                } else {
                    save_v74_raw(best_out, model, &opt);
                }
                write_manifest(best_out + ".json", best_out, opt.step, cand, best_val);
                std::cout << "V74_SDFT_BEST_SAVED step=" << opt.step
                          << " val_bpb=" << cand
                          << " kind=" << (cand_is_teacher ? "teacher" : "raw")
                          << " saved=" << best_out << "\n" << std::flush;
            }
            if (patience > 0 && step > 0 && bad_evals >= patience) {
                early_stop = true;
                std::cout << "V74_SDFT_EARLY_STOP step=" << step
                          << " bad_evals=" << bad_evals << "\n" << std::flush;
            }
            return b_raw;
        };
        std::cout << "V74_SDFT_START params=" << params
                  << " trainable_params=" << trainable
                  << " scope=" << scope
                  << " pairs=" << pairs_path
                  << " pairs_count=" << pairs.size()
                  << " skipped_pairs=" << skipped_pairs
                  << " sdft_bridge=" << model.cfg.fusion.deep_expand_sdft_bridge
                  << " icl_bridge=" << model.cfg.fusion.deep_expand_icl_bridge
                  << " multilevel_parse=" << model.cfg.fusion.deep_expand_multilevel_parse
                  << " teacher_alpha=" << teacher_alpha
                  << " max_new=" << max_new
                  << " skip_bytes=" << skip_bytes
                  << " rollout_temp=" << rollout_temp
                  << " teacher_style=" << teacher_style
                  << " demo_mode=" << demo_mode
                  << " stop_newline=" << (stop_newline ? 1 : 0)
                  << " anchor_weight=" << anchor_weight
                  << " replay_ratio=" << replay_ratio
                  << " replay_memory=" << replay_memory
                  << " episodic_concept_writes=" << episodic_concept_writes
                  << " kl=" << kl_mode
                  << " internal_weight=" << internal_weight
                  << " ce_weight=" << ce_weight
                  << " icl_ce_weight=" << icl_ce_weight
                  << " icl_max_answer=" << icl_max_answer
                  << " icl_ce_every=" << icl_ce_every
                  << " icl_ce_batch=" << icl_ce_batch
                  << " aux_weight=" << aux_weight
                  << " batch=" << batch
                  << " lr=" << lr
                  << " seed=" << seed << "\n" << std::flush;
        std::mt19937_64 rng((uint64_t)seed + (uint64_t)opt.step * 1000003ULL);
        vector<size_t> epoch_pool(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) epoch_pool[i] = i;
        if (single_epoch) {
            if (curriculum_stages > 1) {
                vector<size_t> ordered;
                ordered.reserve(epoch_pool.size());
                for (int64_t st = 0; st < curriculum_stages; ++st) {
                    size_t lo = epoch_pool.size() * (size_t)st / (size_t)curriculum_stages;
                    size_t hi = epoch_pool.size() * (size_t)(st + 1) / (size_t)curriculum_stages;
                    vector<size_t> chunk(epoch_pool.begin() + lo, epoch_pool.begin() + hi);
                    std::shuffle(chunk.begin(), chunk.end(), rng);
                    ordered.insert(ordered.end(), chunk.begin(), chunk.end());
                }
                epoch_pool.swap(ordered);
            } else {
                std::shuffle(epoch_pool.begin(), epoch_pool.end(), rng);
            }
            std::cout << "V74_SDFT_EPOCH pairs=" << epoch_pool.size()
                      << " batch=" << batch
                      << " curriculum_stages=" << curriculum_stages << "\n" << std::flush;
        }
        size_t epoch_pos = 0;
        int64_t planned_steps = 0;
        if (single_epoch) {
            planned_steps = (int64_t)(epoch_pool.size() / (size_t)batch);
            if (steps > 0) planned_steps = std::min(planned_steps, steps);
        } else if (!time_mode) {
            planned_steps = steps;
        }
        torch::manual_seed(seed);
        bool old_training = model.training;
        model.training = args.has("dropout") ? args.b("dropout", true) : !args.has("no-dropout");
        eval_now(opt.step);
        opt.zero_grad(model.W);
        std::cout << std::setprecision(8);
        t0 = now_s();
        int64_t steps_done = 0;
        struct EpEntry {
            vector<uint8_t> sprompt;
            vector<uint8_t> y;
            vector<float> tl;
        };
        std::deque<EpEntry> episodic;
        vector<string> ep_concept_lines;
        for (int64_t step = 1;; ++step) {
            if (single_epoch) {
                if (epoch_pos + (size_t)batch > epoch_pool.size()) break;
                if (steps > 0 && steps_done >= steps) break;
            } else {
                if (!time_mode && steps_done >= steps) break;
                if (time_mode && steps_done >= 1 && (now_s() - t0) >= duration) break;
            }
            if (early_stop) break;
            float cur_lr = lr;
            if (lr_schedule == "cosine") {
                int64_t si = opt.step;
                if (warmup_steps > 0 && si < warmup_steps) {
                    cur_lr = lr * (float)(si + 1) / (float)warmup_steps;
                } else {
                    double prog = 0.0;
                    if (planned_steps > 0)
                        prog = (double)(si - warmup_steps) /
                               (double)std::max<int64_t>(1, planned_steps - warmup_steps - 1);
                    else if (time_mode && duration > 0.0)
                        prog = (now_s() - t0) / duration;
                    prog = std::max(0.0, std::min(1.0, prog));
                    float min_lr = lr * min_lr_ratio;
                    cur_lr = min_lr + 0.5f * (lr - min_lr) *
                        (1.0f + (float)std::cos(3.14159265358979323846 * prog));
                }
                opt.lr = cur_lr;
            }
            if (prefetch) {
                int64_t ccount = 0;
                vector<float> crow;
                if (prefetch->pop(ccount, crow)) {
                    int64_t w = model.concept_field_apply_rows(ccount, crow);
                    concept_written += w;
                }
            }
            opt.zero_grad(model.W);
            double step_kl = 0.0, step_aux = 0.0, step_int = 0.0, step_ce = 0.0;
            double step_anchor = 0.0, step_icl = 0.0;
            int64_t step_samples = 0, step_bytes = 0, step_replay = 0;
            for (int64_t bi = 0; bi < batch; ++bi) {
                size_t pi;
                if (single_epoch) {
                    pi = epoch_pool[epoch_pos++];
                } else {
                    std::uniform_int_distribution<size_t> dist(0, pairs.size() - 1);
                    pi = dist(rng);
                }
                const auto& rec = pairs[pi];
                bool use_replay = replay_ratio > 0.0f && !episodic.empty() &&
                    std::uniform_real_distribution<double>(0.0, 1.0)(rng) <
                    (double)replay_ratio;
                vector<uint8_t> sprompt, tprompt, y;
                Tensor stored_tl;
                if (use_replay) {
                    std::uniform_int_distribution<size_t> ed(0, episodic.size() - 1);
                    const auto& ep = episodic[ed(rng)];
                    sprompt = ep.sprompt;
                    y = ep.y;
                    int64_t ec = (int64_t)(ep.tl.size() / 8);
                    stored_tl = torch::from_blob((void*)ep.tl.data(),
                                                 {1, ec, 8},
                                                 torch::TensorOptions().dtype(torch::kFloat32))
                                    .clone().to(dev).to(torch::kFloat32);
                } else {
                    sprompt = v74_sdft_student_prompt(rec);
                    size_t di = pi;
                    size_t np = pairs.size();
                    if (demo_mode == "retrieved") {
                        di = nearest_demos[pi];
                    } else if (demo_mode == "shuffled") {
                        di = (pi + 1) % np;
                    } else if (demo_mode == "distractor") {
                        di = (pi + np / 2) % np;
                    } else if (demo_mode == "random") {
                        std::uniform_int_distribution<size_t> dd(0, np - 1);
                        if (np > 1) {
                            do { di = dd(rng); } while (di == pi);
                        }
                    }
                    if (demo_mode != "retrieved" && demo_mode != "self" &&
                        np > 1 && di == pi)
                        di = (pi + 1) % np;
                    tprompt = v74_sdft_teacher_prompt(
                        rec, teacher_style, demo_mode == "self" ? nullptr : &pairs[di]);
                    if (sprompt.empty() || tprompt.empty()) continue;
                    if ((int64_t)tprompt.size() + max_new > 2048) continue;
                    V74GenOpts gopt;
                    gopt.max_new_bytes = (int)max_new;
                    gopt.greedy = false;
                    gopt.byte_decode = false;
                    gopt.temperature = rollout_temp;
                    gopt.top_k = 0;
                    gopt.top_p = 1.0f;
                    gopt.min_p = 0.0f;
                    gopt.repetition_penalty = 1.0f;
                    gopt.repetition_window = 0;
                    gopt.frequency_penalty = 0.0f;
                    gopt.presence_penalty = 0.0f;
                    gopt.no_repeat_ngram = 0;
                    gopt.stop_on_sentence = false;
                    gopt.stop_on_newline = stop_newline;
                    gopt.stop_min_bytes = 1;
                    gopt.utf8_clean = false;
                    gopt.seed = (uint64_t)seed + (uint64_t)opt.step * 1000003ULL +
                                (uint64_t)bi * 7919ULL + (uint64_t)(pi + 1) * 15485863ULL;
                    model.training = false;
                    auto gout = model.generate_bytes(sprompt, gopt);
                    model.training = old_training;
                    y.assign(gout.begin() + sprompt.size(), gout.end());
                }
                int64_t C = (int64_t)y.size();
                if (C <= skip_bytes) continue;
                int64_t P_s = (int64_t)sprompt.size();
                vector<uint8_t> sseq = sprompt;
                sseq.insert(sseq.end(), y.begin(), y.end());
                int64_t T_s = (int64_t)sseq.size() - 1;
                vector<float> siv, stv;
                raw_to_bit_pair(sseq, 1, (int)T_s, siv, stv);
                auto inp_s = float_vec_tensor(siv, 1, (int)T_s, dev);
                auto tgt_s = float_vec_tensor(stv, 1, (int)T_s, dev);
                int64_t s_start = P_s - 1;
                int64_t L = C - skip_bytes;
                Tensor t_logits, t_aux, t_state, t_reason;
                Tensor t_mon, t_meta, t_pi;
                int64_t t_start = 0;
                if (!use_replay) {
                    int64_t P_t = (int64_t)tprompt.size();
                    vector<uint8_t> tseq = tprompt;
                    tseq.insert(tseq.end(), y.begin(), y.end());
                    int64_t T_t = (int64_t)tseq.size() - 1;
                    vector<float> tiv, ttv;
                    raw_to_bit_pair(tseq, 1, (int)T_t, tiv, ttv);
                    auto inp_t = float_vec_tensor(tiv, 1, (int)T_t, dev);
                    auto tgt_t = float_vec_tensor(ttv, 1, (int)T_t, dev);
                    torch::NoGradGuard ng;
                    swap_to_teacher();
                    bool old_tr_t = model.training;
                    model.training = false;
                    auto tout = model.forward_components(
                        inp_t, tgt_t, Tensor(), Tensor(),
                        &t_aux, &t_state, &t_reason,
                        &t_mon, &t_meta, &t_pi);
                    t_logits = tout.first.detach().to(torch::kFloat32);
                    if (t_aux.defined()) t_aux = t_aux.detach().to(torch::kFloat32);
                    if (t_state.defined()) t_state = t_state.detach().to(torch::kFloat32);
                    if (t_reason.defined()) t_reason = t_reason.detach().to(torch::kFloat32);
                    if (t_mon.defined()) t_mon = t_mon.detach().to(torch::kFloat32);
                    if (t_meta.defined()) t_meta = t_meta.detach().to(torch::kFloat32);
                    if (t_pi.defined()) t_pi = t_pi.detach().to(torch::kFloat32);
                    model.training = old_tr_t;
                    restore_from_teacher();
                    t_start = P_t - 1;
                    if (replay_memory > 0) {
                        auto tlc = t_logits.slice(1, t_start, t_start + C)
                                            .to(torch::kCPU, torch::kFloat32)
                                            .contiguous();
                        vector<float> tv((size_t)tlc.numel());
                        std::memcpy(tv.data(), tlc.data_ptr<float>(),
                                    tv.size() * sizeof(float));
                        episodic.push_back({sprompt, y, std::move(tv)});
                        while ((int64_t)episodic.size() > replay_memory)
                            episodic.pop_front();
                    }
                    if (episodic_concept_writes > 0) {
                        if (model.cfg.fusion.deep_expand_multilevel_parse != 0) {
                            auto el = v74_extract_multilevel_concepts(
                                rec.query + " " + rec.demo,
                                std::max<int64_t>(2, episodic_concept_writes * 2));
                            for (auto& ln : el) ep_concept_lines.push_back(ln);
                        } else {
                            ep_concept_lines.push_back(rec.query + " => " + rec.demo);
                        }
                    }
                }
                Tensor s_aux, s_state, s_reason;
                Tensor s_mon, s_meta, s_pi;
                auto sout = model.forward_components(
                    inp_s, tgt_s, Tensor(), Tensor(),
                    &s_aux, &s_state, &s_reason,
                    &s_mon, &s_meta, &s_pi);
                auto s_logits_all = sout.first.to(torch::kFloat32);
                Tensor a_logits_all;
                if (anchor_weight > 0.0f) {
                    torch::NoGradGuard ng;
                    swap_to_anchor();
                    bool old_tr_a = model.training;
                    model.training = false;
                    auto aout = model.forward_components(inp_s, tgt_s, Tensor(), Tensor());
                    a_logits_all = aout.first.detach().to(torch::kFloat32);
                    model.training = old_tr_a;
                    restore_from_anchor();
                }
                auto sl = s_logits_all.slice(1, s_start, s_start + C)
                                        .slice(1, skip_bytes, C);
                Tensor tl;
                if (use_replay) tl = stored_tl.slice(1, skip_bytes, C);
                else tl = t_logits.slice(1, t_start, t_start + C)
                                  .slice(1, skip_bytes, C);
                auto zs = sl / logit_temp;
                auto zt = tl / logit_temp;
                auto lsm = [](const Tensor& z) { return -torch::softplus(-z); };
                auto ls1m = [](const Tensor& z) { return -torch::softplus(z); };
                Tensor kl_bits;
                if (kl_mode == "forward") {
                    auto q = torch::sigmoid(zt);
                    kl_bits = q * (lsm(zt) - lsm(zs)) +
                              (1.0f - q) * (ls1m(zt) - ls1m(zs));
                } else if (kl_mode == "reverse") {
                    auto p = torch::sigmoid(zs);
                    kl_bits = p * (lsm(zs) - lsm(zt)) +
                              (1.0f - p) * (ls1m(zs) - ls1m(zt));
                } else {
                    // Generalized JS on factorized bits around a logit mixture.
                    auto lq = lsm(zt);
                    auto l1q = ls1m(zt);
                    auto lp = lsm(zs);
                    auto l1p = ls1m(zs);
                    float a = kl_alpha, b = 1.0f - a;
                    auto lmix = [&](const Tensor& l1, const Tensor& l2) {
                        auto m = torch::maximum(l1 + std::log(b), l2 + std::log(a));
                        return m + torch::log(torch::exp(l1 + std::log(b) - m) +
                                              torch::exp(l2 + std::log(a) - m));
                    };
                    auto lm_p = lmix(lp, lq);
                    auto lm_1p = lmix(l1p, l1q);
                    auto q = torch::sigmoid(zt);
                    auto p = torch::sigmoid(zs);
                    kl_bits = a * (q * (lq - lm_p) + (1.0f - q) * (l1q - lm_1p)) +
                              b * (p * (lp - lm_p) + (1.0f - p) * (l1p - lm_1p));
                }
                auto kl_loss = kl_bits.sum(-1).mean();
                Tensor aux_loss_t, int_loss_t, ce_loss_t, anchor_loss_t, icl_loss_t;
                if (!use_replay && icl_ce_weight > 0.0f &&
                    (icl_ce_every <= 1 || (steps_done % icl_ce_every) == 0) &&
                    bi < icl_ce_batch) {
                    vector<uint8_t> gold(rec.demo.begin(), rec.demo.end());
                    if ((int64_t)gold.size() > icl_max_answer)
                        gold.resize((size_t)icl_max_answer);
                    if (!gold.empty() && !tprompt.empty()) {
                        vector<uint8_t> dseq = tprompt;
                        dseq.insert(dseq.end(), gold.begin(), gold.end());
                        int64_t P_d = (int64_t)tprompt.size();
                        int64_t C_d = (int64_t)gold.size();
                        int64_t T_d = (int64_t)dseq.size() - 1;
                        vector<float> div, dtv;
                        raw_to_bit_pair(dseq, 1, (int)T_d, div, dtv);
                        auto inp_d = float_vec_tensor(div, 1, (int)T_d, dev);
                        auto tgt_d = float_vec_tensor(dtv, 1, (int)T_d, dev);
                        auto dout = model.forward_components(
                            inp_d, tgt_d, Tensor(), Tensor());
                        auto dl = dout.first.to(torch::kFloat32)
                                     .slice(1, P_d - 1, P_d - 1 + C_d);
                        auto dy = tgt_d.slice(1, P_d - 1, P_d - 1 + C_d)
                                       .to(torch::kFloat32);
                        auto dmv = torch::maximum(dl, torch::zeros_like(dl));
                        auto dbce = dmv - dl * dy +
                                    torch::log1p(torch::exp(-dl.abs()));
                        icl_loss_t = dbce.mean();
                    }
                }
                if (anchor_weight > 0.0f && a_logits_all.defined()) {
                    auto al = a_logits_all.slice(1, s_start, s_start + C)
                                          .slice(1, skip_bytes, C);
                    auto za = al / logit_temp;
                    auto p = torch::sigmoid(zs);
                    anchor_loss_t = (p * (lsm(zs) - lsm(za)) +
                                     (1.0f - p) * (ls1m(zs) - ls1m(za)))
                                        .sum(-1).mean();
                }
                if (!use_replay && aux_weight > 0.0f && s_aux.defined()) {
                    auto ah = s_aux.to(torch::kFloat32)
                                  .reshape({1, T_s, V74_THOUGHT_HORIZONS, 8});
                    const int offsets[V74_THOUGHT_HORIZONS] = {0, 1, 2, 3};
                    Tensor sum_loss;
                    int used = 0;
                    for (int k = 0; k < V74_THOUGHT_HORIZONS; ++k) {
                        int off = offsets[k];
                        int64_t Lh = C - skip_bytes - off;
                        if (Lh <= 0) continue;
                        auto al = ah.slice(1, s_start + skip_bytes,
                                           s_start + skip_bytes + Lh).select(2, k);
                        auto yt = tgt_s.slice(1, s_start + skip_bytes + off,
                                              s_start + skip_bytes + off + Lh);
                        auto amv = torch::maximum(al, torch::zeros_like(al));
                        auto abce = amv - al * yt +
                                    torch::log1p(torch::exp(-al.abs()));
                        auto aloss = abce.mean();
                        sum_loss = used == 0 ? aloss : sum_loss + aloss;
                        ++used;
                    }
                    if (used > 0) aux_loss_t = sum_loss / (float)used;
                }
                if (!use_replay && ce_weight > 0.0f) {
                    auto yb = tgt_s.slice(1, s_start + skip_bytes, s_start + C)
                                   .to(torch::kFloat32);
                    auto mv = torch::maximum(sl, torch::zeros_like(sl));
                    ce_loss_t = (mv - sl * yb +
                                 torch::log1p(torch::exp(-sl.abs()))).mean();
                }
                if (!use_replay && internal_weight > 0.0f) {
                    if (!s_aux.defined() || !s_state.defined() || !s_reason.defined() ||
                        !t_aux.defined() || !t_state.defined() || !t_reason.defined())
                        throw std::runtime_error("v74-sdft-train: bridge missing internal states");
                    auto bflat = model.member_tail_view(
                        v74_sdft_bridge_offset(model.cfg), 128, {128});
                    auto g_aux = torch::sigmoid(bflat.slice(0, 0, 32));
                    auto g_state = torch::sigmoid(bflat.slice(0, 32, 96));
                    auto g_reason = torch::sigmoid(bflat.slice(0, 96, 128));
                    auto sa = s_aux.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                    auto ta = t_aux.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                    auto ss = s_state.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                    auto ts = t_state.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                    auto sr = s_reason.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                    auto tr = t_reason.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                    if (sa.size(-1) != 32 || ss.size(-1) != 64 || sr.size(-1) != 32)
                        throw std::runtime_error("v74-sdft-train: bridge state dimension mismatch");
                    auto la = ((sa - ta).pow(2) * g_aux.reshape({1, 1, 32})).mean();
                    auto ls = ((ss - ts).pow(2) * g_state.reshape({1, 1, 64})).mean();
                    auto lr_ = ((sr - tr).pow(2) * g_reason.reshape({1, 1, 32})).mean();
                    if (model.cfg.fusion.deep_expand_icl_bridge != 0) {
                        if (!s_mon.defined() || !s_meta.defined() || !s_pi.defined() ||
                            !t_mon.defined() || !t_meta.defined() || !t_pi.defined())
                            throw std::runtime_error("v74-sdft-train: ICL bridge missing monitor/meta/pi states");
                        int64_t poff = v74_icl_bridge_offset(model.cfg) +
                                       v74_icl_adapter_size(model.cfg);
                        auto ptake = [&](vector<int64_t> sh, int64_t n) {
                            auto v = model.member_tail_view(poff, n, sh);
                            poff += n;
                            return v.to(torch::kFloat32);
                        };
                        auto P_aux = ptake({32, 32}, 32 * 32);
                        auto b_aux = ptake({32}, 32);
                        auto P_state = ptake({64, 64}, 64 * 64);
                        auto b_state = ptake({64}, 64);
                        auto P_reason = ptake({32, 32}, 32 * 32);
                        auto b_reason = ptake({32}, 32);
                        auto P_mon = ptake({96, 96}, 96 * 96);
                        auto b_mon = ptake({96}, 96);
                        auto P_meta = ptake({32, 32}, 32 * 32);
                        auto b_meta = ptake({32}, 32);
                        auto P_pi = ptake({7, 7}, 7 * 7);
                        auto b_pi = ptake({7}, 7);
                        auto sa_p = sa.matmul(P_aux.t()) + b_aux;
                        auto ss_p = ss.matmul(P_state.t()) + b_state;
                        auto sr_p = sr.matmul(P_reason.t()) + b_reason;
                        la = ((sa_p - ta).pow(2) * g_aux.reshape({1, 1, 32})).mean();
                        ls = ((ss_p - ts).pow(2) * g_state.reshape({1, 1, 64})).mean();
                        lr_ = ((sr_p - tr).pow(2) * g_reason.reshape({1, 1, 32})).mean();
                        auto sm = s_mon.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                        auto tm = t_mon.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                        auto sg = s_meta.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                        auto tg = t_meta.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                        auto spi = s_pi.to(torch::kFloat32).slice(1, s_start + skip_bytes, s_start + C);
                        auto tpi = t_pi.to(torch::kFloat32).slice(1, t_start + skip_bytes, t_start + C);
                        if (sm.size(-1) != 96 || sg.size(-1) != 32 || spi.size(-1) != 7)
                            throw std::runtime_error("v74-sdft-train: ICL bridge state dimension mismatch");
                        auto lm = ((sm.matmul(P_mon.t()) + b_mon - tm).pow(2)).mean();
                        auto lg = ((sg.matmul(P_meta.t()) + b_meta - tg).pow(2)).mean();
                        auto lp = ((spi.matmul(P_pi.t()) + b_pi - tpi).pow(2)).mean();
                        int_loss_t = (la + ls + lr_ + lm + lg + lp) / 6.0f;
                    } else {
                        int_loss_t = (la + ls + lr_) / 3.0f;
                    }
                }
                auto total = kl_loss;
                if (anchor_loss_t.defined()) {
                    step_anchor += anchor_loss_t.item<double>();
                    total = total + anchor_weight * anchor_loss_t;
                }
                if (aux_loss_t.defined()) {
                    step_aux += aux_loss_t.item<double>();
                    total = total + aux_weight * aux_loss_t;
                }
                if (int_loss_t.defined()) {
                    step_int += int_loss_t.item<double>();
                    total = total + internal_weight * int_loss_t;
                }
                if (ce_loss_t.defined()) {
                    step_ce += ce_loss_t.item<double>();
                    total = total + ce_weight * ce_loss_t;
                }
                if (icl_loss_t.defined()) {
                    step_icl += icl_loss_t.item<double>();
                    total = total + icl_ce_weight * icl_loss_t;
                }
                step_kl += kl_loss.item<double>();
                step_bytes += L;
                if (use_replay) ++step_replay;
                ++step_samples;
                (total / (float)batch).backward();
            }
            if (step_samples == 0) {
                if (single_epoch) continue;
                if (time_mode && (now_s() - t0) >= duration) break;
                if (!time_mode && steps_done + step > steps) break;
                continue;
            }
            double gnorm = opt.update(model.W, grad_clip);
            model.clear_bf16_cache();
            if (teacher_alpha > 0.0f) {
                torch::NoGradGuard ng;
                for (auto& k : train_keys) {
                    auto& th = teacher.at(k);
                    th.mul_(1.0f - teacher_alpha)
                      .add_(model.W.at(k).detach(), teacher_alpha);
                }
            }
            if (episodic_concept_writes > 0 &&
                (int64_t)ep_concept_lines.size() >= episodic_concept_writes) {
                int64_t nw = std::min<int64_t>(episodic_concept_writes,
                                               (int64_t)ep_concept_lines.size());
                vector<string> bl(ep_concept_lines.begin(),
                                  ep_concept_lines.begin() + nw);
                vector<float> rows;
                v74_encode_concept_rows(bl, 0, nw,
                                        model.cfg.fusion.concept_field_dim, rows);
                int64_t w = model.concept_field_apply_rows(nw, rows);
                concept_written += w;
                ep_concept_lines.erase(ep_concept_lines.begin(),
                                       ep_concept_lines.begin() + nw);
            }
            ++steps_done;
            double elapsed = now_s() - t0;
            if (step == 1 || log_every > 0 && (steps_done % log_every == 0)) {
                double inv_s = 1.0 / (double)step_samples;
                std::cout << "V74_SDFT step=" << opt.step
                          << " kl=" << (step_kl * inv_s)
                          << " aux=" << (step_aux * inv_s)
                          << " internal=" << (step_int * inv_s)
                          << " ce=" << (step_ce * inv_s)
                          << " icl=" << (step_icl * inv_s)
                          << " anchor=" << (step_anchor * inv_s)
                          << " samples=" << step_samples
                          << " replay=" << step_replay
                          << " y_bytes=" << step_bytes
                          << " lr=" << opt.lr
                          << " grad_norm=" << gnorm
                          << " elapsed=" << elapsed << "\n" << std::flush;
            }
            if (eval_every > 0 && steps_done % eval_every == 0) eval_now(opt.step);
            if (save_every > 0 && steps_done % save_every == 0) {
                save_v74_raw(out, model, &opt);
                std::cout << "V74_SDFT_SAVED step=" << opt.step
                          << " saved=" << out << "\n" << std::flush;
            }
        }
        if (prefetch) prefetch->finish();
        model.training = false;
        double final_val = eval_now(opt.step);
        save_v74_raw(out, model, &opt);
        if (!manifest_path.empty())
            write_manifest(manifest_path, out, opt.step, final_val, best_val);
        if (!teacher_out.empty()) {
            swap_to_teacher();
            save_v74_raw(teacher_out, model, nullptr);
            if (!manifest_path.empty())
                write_manifest(teacher_out + ".json", teacher_out, opt.step,
                               last_teacher_val, best_val);
            restore_from_teacher();
        }
        model.training = old_training;
        if (model.cfg.fusion.concept_field_units > 0 &&
            (model.has("fusion.concept_field.write_cursor") ||
             model.has("fusion.param_field.write_cursor"))) {
            int64_t ccur = model.concept_field_cursor();
            std::cout << "V74_SDFT_CONCEPTS written=" << concept_written
                      << " cursor=" << ccur
                      << " capacity=" << model.cfg.fusion.concept_field_units
                      << " param_backed=" << model.cfg.fusion.concept_field_param_backed
                      << " free=" << (model.cfg.fusion.concept_field_units - ccur)
                      << "\n";
        }
        std::cout << "V74_SDFT_DONE opt_step=" << opt.step
                  << " params=" << v74_param_count(model.W)
                  << " final_val_bpb=" << final_val
                  << " final_teacher_bpb=" << last_teacher_val
                  << " best_val_bpb=" << (eval_offsets.empty() ? -1.0 : best_val)
                  << " best_val_step=" << best_step
                  << " best_val_kind=" << best_kind
                  << " pairs=" << pairs.size()
                  << " saved=" << out;
        if (!best_out.empty()) std::cout << " best_out=" << best_out;
        if (!teacher_out.empty()) std::cout << " teacher_out=" << teacher_out;
        if (!manifest_path.empty()) std::cout << " manifest=" << manifest_path;
        std::cout << "\n";
        return 0;
    }
    if (mode == "v74-generate") {
        model.training = false;
        torch::NoGradGuard ng;
        bool gen_amp = args.has("amp") ? args.b("amp", true) : false;
        std::unique_ptr<AutoCast> gen_ac;
        if (gen_amp) gen_ac = std::make_unique<AutoCast>(true);
        vector<uint8_t> prompt;
        if (args.has("prompt-file")) {
            auto praw = v74_read_file_bytes(args.get("prompt-file"));
            string ptext = v74_decode_text(praw, args.get("prompt-encoding", "auto"));
            prompt.assign(ptext.begin(), ptext.end());
        } else {
            string ps = args.get("prompt", "The meaning of");
            prompt.assign(ps.begin(), ps.end());
        }
        string demo_file = args.get("demo-file", "");
        if (!demo_file.empty()) {
            auto draw = v74_read_file_bytes(demo_file);
            string dtext = v74_decode_text(draw, args.get("demo-encoding", "auto"));
            string q = v74_sdft_trim_line(string(prompt.begin(), prompt.end()));
            string d = v74_sdft_trim_line(dtext);
            string style = args.get("demo-style", "incontext");
            string s;
            if (style == "paper") {
                s = q;
                s += "\n\nThis is an example for a response to the question:\n";
                s += d;
                s += "\n\nNow answer with a response of your own, including the thinking process:\n";
            } else {
                s = q;
                s += "\n";
                s += d;
                s += "\n\n";
                s += q;
                s += "\n";
            }
            prompt.assign(s.begin(), s.end());
        }
        V74GenOpts gopt;
        gopt.max_new_bytes = (int)args.i("max-new-bytes", 160);
        if (gopt.max_new_bytes < 0)
            throw std::runtime_error("v74-generate: --max-new-bytes must be >= 0");
        gopt.greedy = args.has("greedy") || args.b("greedy", false);
        gopt.temperature = args.f("temperature", 0.85f);
        gopt.seed = (uint64_t)args.i("seed", 7401);
        string decode = args.get("decode", "byte");
        if (decode != "byte" && decode != "bit")
            throw std::runtime_error("v74-generate: --decode must be byte|bit");
        gopt.byte_decode = (decode == "byte") && !gopt.greedy;
        gopt.top_k = (int)args.i("top-k", 64);
        gopt.top_p = args.f("top-p", 0.92f);
        gopt.min_p = args.f("min-p", 0.02f);
        gopt.repetition_penalty = args.f("repetition-penalty", 1.1f);
        gopt.repetition_window = (int)args.i("repetition-window", 128);
        gopt.frequency_penalty = args.f("frequency-penalty", 0.0f);
        gopt.presence_penalty = args.f("presence-penalty", 0.0f);
        gopt.no_repeat_ngram = (int)args.i("block-ngram", 4);
        gopt.stop_on_sentence = args.has("stop-on-sentence") ||
                                args.b("stop-on-sentence", false);
        gopt.stop_on_newline = args.has("stop-on-newline") ||
                               args.b("stop-on-newline", false);
        gopt.stop_min_bytes = (int)args.i("min-new-bytes", 0);
        gopt.utf8_clean = !(args.has("raw-bytes") || args.b("raw-bytes", false));
        if (gopt.stop_min_bytes < 0)
            throw std::runtime_error("v74-generate: --min-new-bytes must be >=0");
        if (gopt.top_k < 0 || gopt.top_p <= 0.0f || gopt.top_p > 1.0f ||
            gopt.min_p < 0.0f || gopt.min_p >= 1.0f ||
            gopt.repetition_penalty <= 0.0f || gopt.no_repeat_ngram < 0)
            throw std::runtime_error("v74-generate: invalid decoding parameters");
        float expand_scale = args.f("expand-scale", 1.0f);
        if (expand_scale < 0.0f || expand_scale > 4.0f)
            throw std::runtime_error("v74-generate: --expand-scale must be 0..4");
        model.inference_expand_scale = expand_scale;
        bool online_concepts = args.has("online-concepts")
                                   ? args.b("online-concepts", true)
                                   : (model.cfg.fusion.deep_expand_multilevel_parse != 0);
        int64_t online_concept_rows = 0;
        if (online_concepts && !prompt.empty()) {
            string itext(prompt.begin(), prompt.end());
            online_concept_rows = model.concept_field_ingest_multilevel(
                itext, args.i("online-concept-lines", 16));
        }
        auto out = model.generate_bytes(prompt, gopt);
        string outpath = args.get("out", "");
        string outenc = args.get("out-encoding", "utf-8");
        vector<uint8_t> outbytes = out;
        if (outenc == "utf-16le" || outenc == "utf16le") {
            outbytes = v74_encode_utf16(out, true, !args.has("no-bom"));
        } else if (outenc == "utf-16be" || outenc == "utf16be") {
            outbytes = v74_encode_utf16(out, false, !args.has("no-bom"));
        } else if (outenc != "utf-8" && outenc != "utf8") {
            throw std::runtime_error("v74-generate: unsupported --out-encoding " + outenc);
        }
        if (!outpath.empty()) {
            std::ofstream f(outpath, std::ios::binary);
            if (!f) throw std::runtime_error("cannot write " + outpath);
            f.write((const char*)outbytes.data(), (std::streamsize)outbytes.size());
        }
        std::cout << "V74_GENERATE_BEGIN\n";
        std::cout.write((const char*)out.data(), (std::streamsize)out.size());
        std::cout << "\nV74_GENERATE_END\n";
        std::cout << "V74_GENERATE_DONE bytes=" << out.size()
                  << " new=" << (out.size() - prompt.size())
                  << " cap=" << gopt.max_new_bytes
                  << " stop_on_sentence=" << (gopt.stop_on_sentence ? 1 : 0)
                  << " stop_on_newline=" << (gopt.stop_on_newline ? 1 : 0)
                  << " min_new=" << gopt.stop_min_bytes
                  << " greedy=" << (gopt.greedy ? 1 : 0)
                  << " decode=" << (gopt.byte_decode ? "byte" : "bit")
                  << " temperature=" << gopt.temperature
                  << " top_k=" << gopt.top_k
                  << " top_p=" << gopt.top_p
                  << " min_p=" << gopt.min_p
                  << " repetition_penalty=" << gopt.repetition_penalty
                  << " repetition_window=" << gopt.repetition_window
                  << " frequency_penalty=" << gopt.frequency_penalty
                  << " presence_penalty=" << gopt.presence_penalty
                  << " no_repeat_ngram=" << gopt.no_repeat_ngram
                  << " utf8_clean=" << (gopt.utf8_clean ? 1 : 0)
                  << " expand_scale=" << expand_scale
                  << " seed=" << gopt.seed
                  << " out_encoding=" << outenc
                  << " out_bytes=" << outbytes.size()
                  << " demo_conditional=" << (demo_file.empty() ? 0 : 1)
                  << " online_concepts=" << (online_concepts ? 1 : 0)
                  << " online_concept_rows=" << online_concept_rows
                  << " inc_gen=" << (model.incremental_generate ? 1 : 0)
                  << " multilevel_parse=" << model.cfg.fusion.deep_expand_multilevel_parse;
        if (!outpath.empty()) std::cout << " out=" << outpath;
        std::cout << "\n";
        return 0;
    }
    if (mode == "v74-parity") {
        string ref = args.get("ref", "");
        if (ref.empty()) throw std::runtime_error("v74-parity requires --ref ref.npz");
        auto inp = npz_load_tensor(ref, "inp", dev).unsqueeze(0);
        auto tgt = npz_load_tensor(ref, "tgt", dev).unsqueeze(0);
        auto retr = npz_load_tensor(ref, "retr", dev).unsqueeze(0);
        int T = inp.size(1);
        auto rm = torch::ones({1, T}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto ref_logits = npz_load_tensor(ref, "logits", dev);
        auto ref_core = npz_load_tensor(ref, "core_logits", dev);
        auto ref_branch = npz_load_tensor(ref, "branch_logits", dev);
        auto ref_hc = npz_load_tensor(ref, "hc", dev);
        auto ref_d1 = npz_load_tensor(ref, "d1", dev);
        auto ref_d2 = npz_load_tensor(ref, "d2", dev);
        auto ref_d3 = npz_load_tensor(ref, "d3", dev);
        model.training = false;
        torch::NoGradGuard ng;
        auto core = model.bit_core_forward(inp, tgt);
        auto hc = core.first;
        auto core_logits = core.second;
        auto lbr = model.long_branch_forward(inp, tgt, retr, rm);
        auto branch_logits = lbr.first;
        auto d1 = model.defmem_read(hc, tgt, "definition_memory", model.cfg.dm1);
        auto d2 = model.defmem_read(hc, tgt, "definition_memory2", model.cfg.dm2);
        auto d3 = model.lex_read(hc, tgt);
        auto full = model.forward_components(inp, tgt, retr, rm);
        auto logits = full.first;
        auto squeeze0 = [](const Tensor& x) { return x.dim() > 0 && x.size(0) == 1 ? x.squeeze(0) : x; };
        float e_hc = max_abs_diff(squeeze0(hc), ref_hc);
        float e_core = max_abs_diff(squeeze0(core_logits), ref_core);
        float e_branch = max_abs_diff(squeeze0(branch_logits), ref_branch);
        float e_d1 = max_abs_diff(squeeze0(d1), ref_d1);
        float e_d2 = max_abs_diff(squeeze0(d2), ref_d2);
        float e_d3 = max_abs_diff(squeeze0(d3), ref_d3);
        float e_logits = max_abs_diff(squeeze0(logits), ref_logits);
        std::cout << std::setprecision(8)
                  << "V74_PARITY T=" << T
                  << " hc=" << e_hc << " core_logits=" << e_core
                  << " branch_logits=" << e_branch
                  << " d1=" << e_d1 << " d2=" << e_d2 << " d3=" << e_d3
                  << " logits=" << e_logits << "\n";
        float maxe = std::max({e_hc, e_core, e_branch, e_d1, e_d2, e_d3, e_logits});
        if (maxe > 1e-3f) {
            std::cerr << "V74_PARITY_FAILED max_diff=" << maxe << "\n";
            return 1;
        }
        std::cout << "V74_PARITY_OK\n";
        return 0;
    }
    if (mode == "v74-eval") {
        model.training = false;
        torch::NoGradGuard ng;
        std::cout << std::setprecision(10);
        if (args.has("raw") && !args.has("calib-cache")) {
            string rawp = args.get("raw");
            std::ifstream f(rawp, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("cannot open raw " + rawp);
            int64_t sz = (int64_t)f.tellg();
            f.seekg(0);
            int64_t off = args.i("offset", 0);
            int64_t len = args.i("length", sz - off);
            len = std::min<int64_t>(len, sz - off);
            if (len < 2) throw std::runtime_error("raw segment too short");
            vector<uint8_t> raw((size_t)len);
            f.seekg((std::streamoff)off);
            f.read((char*)raw.data(), (std::streamsize)len);
            int T = (int)len - 1;
            vector<float> iv, tv;
            raw_to_bit_pair(raw, 1, T, iv, tv);
            auto inp = float_vec_tensor(iv, 1, T, dev);
            auto tgt = float_vec_tensor(tv, 1, T, dev);
            auto out = model.forward_components(inp, tgt, Tensor(), Tensor());
            auto bpb = bpb_v74(out.first, tgt);
            std::cout << "V74_EVAL raw_bpb=" << bpb.first << " bytes=" << len
                      << " retrieval=none\n";
            return 0;
        }
        string calib_path = args.get("calib-cache", args.get("raw", ""));
        if (calib_path.empty())
            throw std::runtime_error("v74-eval requires --calib-cache or --raw");
        bool have_cache = args.has("calib-cache");
        vector<uint8_t> raw;
        Tensor retr, retr_full, full_feats_cpu;
        int64_t cache_channels = 0;
        if (have_cache) {
            auto b = v74_cache_tensor(calib_path, "bytes", torch::Device(torch::kCPU));
            b = b.to(torch::kCPU, torch::kUInt8).contiguous();
            if (b.numel() != 8192)
                throw std::runtime_error("expected 4x2048 calib cache bytes");
            const uint8_t* bp = b.data_ptr<uint8_t>();
            raw.assign(bp, bp + b.numel());
            auto feats = v74_cache_tensor(calib_path, "feats", torch::Device(torch::kCPU));
            feats = feats.to(torch::kCPU, torch::kFloat32).contiguous();
            int64_t R = feats.size(2);
            cache_channels = R;
            int64_t Rmodel = model.cfg.n_retrieval_channels;
            if (R < Rmodel)
                throw std::runtime_error("retrieval cache has too few channels");
            auto flat = feats.reshape({-1, R, 8});
            retr = flat.slice(0, 1, flat.size(0)).slice(1, 0, Rmodel)
                       .unsqueeze(0).to(dev, torch::kFloat32).contiguous();
            if (R >= 56)
                full_feats_cpu = flat.slice(0, 1, flat.size(0)).slice(1, 0, 56)
                                     .unsqueeze(0).to(torch::kCPU, torch::kFloat32).contiguous();
            retr_full = retr;
        } else {
            std::ifstream f(calib_path, std::ios::binary | std::ios::ate);
            if (!f) throw std::runtime_error("cannot open " + calib_path);
            int64_t sz = (int64_t)f.tellg(); f.seekg(0);
            raw.resize((size_t)sz); f.read((char*)raw.data(), (std::streamsize)sz);
        }
        int T = (int)raw.size() - 1;
        vector<float> iv, tv;
        raw_to_bit_pair(raw, 1, T, iv, tv);
        auto inp = float_vec_tensor(iv, 1, T, dev);
        auto tgt = float_vec_tensor(tv, 1, T, dev);
        Tensor rm = torch::ones({1, T}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto full = model.forward_components(inp, tgt, retr, rm);
        auto base_logits = full.first;
        auto core_logits = full.second;
        auto base_bpb = bpb_v74(base_logits, tgt);
        std::cout << "V74_EVAL base_bpb=" << base_bpb.first;
        Tensor work_logits = base_logits;
        bool online_bayes = args.b("online-bayes", true) && !args.has("no-online-bayes");
        if (online_bayes && retr.defined()) {
            float prior_full = args.f("bayes-prior-full", 100.0f);
            float b_alpha = args.f("bayes-alpha", 0.4f);
            float b_gamma = args.f("bayes-gamma", 1.0f);
            int R = (int)retr.size(2);
            vector<Tensor> experts;
            experts.push_back(base_logits.to(torch::kFloat32));
            experts.push_back(core_logits.to(torch::kFloat32));
            auto rmask_t = torch::tensor(model.cfg.fusion.retrieval_channel_mask,
                                         torch::TensorOptions().dtype(torch::kFloat32).device(dev));
            for (int ch = 0; ch < R; ++ch) {
                auto v = retr.select(2, ch).to(torch::kFloat32) *
                         rm.to(torch::kFloat32).unsqueeze(-1) * rmask_t.select(0, ch);
                experts.push_back(v);
            }
            auto E_t = torch::stack(experts, 1);
            vector<float> prior(E_t.size(1), 0.0f);
            prior[0] = std::log(std::max(prior_full, 1e-6f));
            work_logits = causal_bayesian_probability_mix(E_t, tgt, prior, b_alpha, b_gamma);
            auto bayes_bpb = bpb_v74(work_logits, tgt);
            std::cout << " bayes_bpb=" << bayes_bpb.first;
        }
        bool online_res = args.b("online-residual", true) && !args.has("no-online-residual");
        if (online_res) {
            if (!retr.defined())
                throw std::runtime_error("online residual requires retrieval cache");
            auto b_cpu = work_logits.to(torch::kCPU, torch::kFloat32).contiguous();
            auto c_cpu = core_logits.to(torch::kCPU, torch::kFloat32).contiguous();
            auto y_cpu = tgt.to(torch::kCPU, torch::kFloat32).contiguous();
            int64_t n_total = b_cpu.numel();
            const float* bp = b_cpu.data_ptr<float>();
            const float* cp = c_cpu.data_ptr<float>();
            const float* yp = y_cpu.data_ptr<float>();
            vector<float> base_v(bp, bp + n_total), core_v(cp, cp + n_total), y_v(yp, yp + n_total);
            vector<float> r_v;
            vector<int> rmask_list;
            int C = 0;
            // v74 official extra channels: old40 + rich16 selected [6,43,45]
            vector<int> extra = cfg_extra_channels(args);
            bool use_extra = !extra.empty();
            if (use_extra) {
                string rich_path = args.get("rich-cache", "");
                Tensor r8;
                if (!rich_path.empty()) {
                    r8 = v74_cache_tensor(rich_path, "feats", torch::Device(torch::kCPU));
                } else if (full_feats_cpu.defined() && cache_channels >= 56) {
                    r8 = full_feats_cpu;
                } else {
                    throw std::runtime_error("online residual extra channels require --rich-cache or a 56-channel --calib-cache");
                }
                r8 = r8.to(torch::kCPU, torch::kFloat32).contiguous();
                int64_t R8 = r8.size(2);
                if (R8 < 56) throw std::runtime_error("rich cache must have 56 channels");
                auto flat8 = r8.reshape({-1, R8, 8});
                auto rich16 = flat8.slice(0, 1, flat8.size(0)).slice(1, 40, 56).unsqueeze(0);
                auto old40 = retr.to(torch::kCPU, torch::kFloat32).contiguous();
                auto comb = torch::cat({old40, rich16}, 2); // [1,T,56,8]
                C = (int)extra.size();
                vector<Tensor> sel;
                for (int idx : extra) {
                    if (idx < 0 || idx >= comb.size(2))
                        throw std::runtime_error("extra residual channel out of range");
                    sel.push_back(comb.select(2, idx)); // [1,T,8]
                }
                // build [1,T,C,8]
                auto rsel = torch::stack(sel, 2).to(torch::kCPU, torch::kFloat32).contiguous();
                const float* rp = rsel.data_ptr<float>();
                r_v.assign(rp, rp + rsel.numel());
                rmask_list.assign(C, 1);
            } else {
                auto old40 = retr.to(torch::kCPU, torch::kFloat32).contiguous();
                C = (int)old40.size(2);
                const float* rp = old40.data_ptr<float>();
                r_v.assign(rp, rp + old40.numel());
                rmask_list.assign(C, 1);
            }
            double lr = args.f("online-residual-lr", 0.025f);
            int buckets = (int)args.i("online-residual-buckets", 5);
            double base_lr_mult = args.f("online-residual-base-lr-mult", 0.0f);
            double bias_lr_mult = args.f("online-residual-bias-lr-mult", 1.25f);
            double grad_decay = args.f("online-residual-grad-decay", 0.995f);
            auto mixed = online_residual_mix_v74(
                base_v, core_v, r_v, rmask_list, y_v, 1, T, C,
                lr, buckets, (int)raw[0], base_lr_mult, bias_lr_mult, grad_decay);
            if (mixed.empty()) throw std::runtime_error("online residual mix failed");
            auto final_t = torch::from_blob(mixed.data(), {1, T, 8},
                                            torch::TensorOptions().dtype(torch::kFloat32)).clone();
            auto fin = bpb_v74(final_t, tgt);
            std::cout << " final_bpb=" << fin.first;
            std::cout << " segments=";
            for (size_t i = 0; i < fin.second.size(); ++i)
                std::cout << (i ? "," : "") << fin.second[i];
        }
        std::cout << "\n";
        return 0;
    }
    if (mode == "v74-check-integration") {
        string rawp = args.get("raw", "");
        if (rawp.empty())
            throw std::runtime_error("v74-check-integration requires --raw");
        auto raw = v74_read_file_bytes(rawp);
        int64_t len = args.i("length", std::min<int64_t>(256, (int64_t)raw.size()));
        if (len < 4 || len > (int64_t)raw.size())
            throw std::runtime_error("v74-check-integration invalid length");
        model.training = false;
        torch::NoGradGuard ng;
        int T = (int)len - 1;
        Tensor inp, tgt;
        v74_make_bit_tensors(raw, 0, T, dev, inp, tgt);
        auto h_core = model.bit_core_encode(inp);
        double worst = 0.0;
        int npos = 0;
        for (int64_t t : {int64_t(0), (int64_t)T / 2, (int64_t)T - 1}) {
            if (t < 0 || t >= T) continue;
            auto hc = h_core.slice(1, t, t + 1);
            auto tb = tgt.slice(1, t, t + 1);
            auto ref = model.defmem_read(hc, tb, "definition_memory", model.cfg.dm1) +
                       model.defmem_read(hc, tb, "definition_memory2", model.cfg.dm2);
            if (!model.concept_param_backed()) ref = ref + model.lex_read(hc, tb);
            auto comps = model.prepare_generation_reads(hc);
            auto got = model.eval_read_components(comps, tb);
            double md = (ref - got).abs().max().item<double>();
            if (md > worst) worst = md;
            ++npos;
        }
        std::cout << "V74_INTEGRATION_CHECK read_prepare_maxdiff=" << worst
                  << " positions=" << npos
                  << " thought_dim=" << model.cfg.fusion.deep_expand_thought_dim
                  << " comps=" << model.prepare_generation_reads(
                         h_core.slice(1, 0, 1)).size() << "\n";
        return 0;
    }
    throw std::runtime_error("unknown v74 mode " + mode);
}

} // namespace v74

// -------------------------------- main logic ---------------------------------
static int run_main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    string mode = args.mode;
    if (args.has("threads")) {
        int t = (int)args.i("threads", 0);
        if (t > 0) torch::set_num_threads(t);
    }
    string device_s = args.get("device", "cpu");
    bool is_cuda = (device_s == "cuda");
    torch::Device dev(torch::kCPU);
    if (is_cuda) {
        try {
            auto probe = torch::zeros({1}, torch::TensorOptions()
                                              .dtype(torch::kFloat32)
                                              .device(torch::kCUDA));
            (void)probe;
            dev = torch::Device(torch::kCUDA);
        } catch (const std::exception& e) {
            std::cerr << "CUDA requested but unavailable: " << e.what() << "\n";
            return 2;
        }
    }
    if (mode == "selftest") return selftest(dev, is_cuda);
    try {
        bool pt_checkpoint = false;
        bool v74_raw_checkpoint = false;
        string pt_path = args.get("checkpoint", args.get("resume", ""));
        if (pt_path.size() >= 3 && pt_path.substr(pt_path.size() - 3) == ".pt")
            pt_checkpoint = true;
        if (!pt_checkpoint && !pt_path.empty() && !v74::file_is_zip(pt_path) &&
            v74::raw_file_has_key(pt_path, "__v74_cfg"))
            v74_raw_checkpoint = true;
        if ((mode == "inspect" || mode == "eval") && (pt_checkpoint || v74_raw_checkpoint)) {
            Args a2 = args;
            if (!a2.has("checkpoint")) a2.kv["checkpoint"] = pt_path;
            string m2 = (mode == "inspect") ? "v74-inspect" : "v74-eval";
            return v74::run_v74_mode(m2, a2, dev);
        }
        if (mode.rfind("v74-", 0) == 0 || mode == "text-to-raw" ||
            mode == "raw-to-text")
            return v74::run_v74_mode(mode, args, dev);
        if (mode == "prepare-wordnet") {
            string dir = args.get("wordnet-dir", "");
            string outtr = args.get("out-train", "");
            string outva = args.get("out-val", "");
            if (dir.empty() || outtr.empty())
                throw std::runtime_error("prepare-wordnet requires --wordnet-dir and --out-train");
            prepare_wordnet_dir(dir, outtr, outva, (int)args.i("val-lines", 512),
                                (int)args.i("seed", 20261231));
            return 0;
        }
        if (mode == "prepare-self") {
            string jp = args.get("jsonl", "");
            if (jp.empty()) throw std::runtime_error("prepare-self requires --jsonl");
            bool include_text = args.b("with-text", true) && !args.has("no-text");
            vector<uint8_t> tr;
            load_jsonl_corpus(jp, args.get("train-split", "train"), include_text, tr);
            if (args.has("out-train")) {
                write_bytes_file(args.get("out-train"), tr);
                std::cout << "WROTE_RAW " << args.get("out-train") << " bytes=" << tr.size() << "\n";
            }
            if (args.has("out-val")) {
                vector<uint8_t> va;
                load_jsonl_corpus(jp, args.get("val-split", "val,dev,test"), include_text, va);
                write_bytes_file(args.get("out-val"), va);
                std::cout << "WROTE_RAW " << args.get("out-val") << " bytes=" << va.size() << "\n";
            }
            return 0;
        }

        bool resumed = args.has("resume");
        Cfg cfg;
        std::map<string, Tensor> loaded;
        Meta meta;
        if (resumed) {
            Cfg lc;
            read_raw_file(args.get("resume"), loaded, lc);
            cfg = lc;
        }
        apply_cfg_args(cfg, args);
        bool use_amp = is_cuda && cfg.amp && !args.has("no-amp");

        if (mode == "inspect") {
            BitFirstModel model(cfg, dev);
            if (resumed) {
                if (loaded.count("__meta")) meta.from_i64(loaded.at("__meta"));
                apply_loaded_weights(loaded, model, dev);
                loaded.clear();
            }
            model.lex_rebuild_state();
            for (auto& kv : model.W) {
                std::cout << kv.first << " shape=" << kv.second.sizes()
                          << " trainable=" << (kv.second.requires_grad() ? 1 : 0)
                          << "\n";
            }
            auto pc = model_param_counts(model);
            std::cout << "PARAMS " << pc.first << " TRAINABLE_PARAMS " << pc.second
                      << " LEXICON_USED " << model.lex_used_count
                      << " LEXICON_FREE " << (cfg.use_lexicon ? cfg.lex_concepts - model.lex_used_count : 0)
                      << "\n";
            return 0;
        }

        if (mode == "eval") {
            if (!resumed) throw std::runtime_error("eval requires --resume");
            BitFirstModel model(cfg, dev);
            if (loaded.count("__meta")) meta.from_i64(loaded.at("__meta"));
            apply_loaded_weights(loaded, model, dev);
            loaded.clear();
            ByteCorpus corpus;
            if (args.has("raw")) {
                if (!corpus.load(args.get("raw")))
                    throw std::runtime_error("cannot load raw " + args.get("raw"));
            } else if (args.has("jsonl")) {
                bool include_text = args.b("with-text", true) && !args.has("no-text");
                vector<uint8_t> b;
                load_jsonl_corpus(args.get("jsonl"), args.get("split", "*"), include_text, b);
                corpus.from_bytes(b);
            } else {
                throw std::runtime_error("eval requires --raw or --jsonl");
            }
            int nseg = (int)args.i("segments", cfg.eval_segments);
            int seglen = (int)args.i("seg-len", std::min(cfg.eval_len, cfg.seq));
            bool online_ngram = args.b("online-ngram", false);
            bool online_mix = args.b("online-mix", false);
            double ng = 0.0, bay = 0.0, mix = 0.0;
            std::cout << std::setprecision(6);
            double bpb = eval_corpus_bpb(model, corpus, nseg, seglen, dev, use_amp,
                                         online_ngram, &ng, &bay, online_mix, &mix);
            std::cout << "EVAL bpb=" << bpb << " bytes=" << corpus.length
                      << " segments=" << nseg << " seg_len=" << seglen;
            if (online_ngram)
                std::cout << " online_ngram_bpb=" << ng << " bayes_mix_bpb=" << bay;
            if (online_mix)
                std::cout << " online_mix_bpb=" << mix;
            std::cout << "\n";
            return 0;
        }

        if (mode == "write-lexicon") {
            if (!resumed) throw std::runtime_error("write-lexicon requires --resume");
            BitFirstModel model(cfg, dev);
            if (loaded.count("__meta")) meta.from_i64(loaded.at("__meta"));
            apply_loaded_weights(loaded, model, dev);
            loaded.clear();
            if (!cfg.use_lexicon) throw std::runtime_error("model has no lexicon");
            string raw = args.has("lexicon-raw") ? args.get("lexicon-raw")
                                                 : args.get("wordnet-train-raw", args.get("raw", ""));
            if (raw.empty()) throw std::runtime_error("write-lexicon requires --lexicon-raw");
            std::ifstream f(raw);
            if (!f) throw std::runtime_error("cannot open " + raw);
            int max_lines = (int)args.i("lex-lines", 1000);
            int min_len = (int)args.i("lex-min-len", 8);
            int max_len = (int)args.i("lex-max-len", 1024);
            string policy = args.get("write-policy", "reject");
            string path_out = args.get("out", args.get("resume"));
            string line;
            int lines_seen = 0, lines_done = 0, chunks_total = 0;
            while (std::getline(f, line) && lines_done < max_lines) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if ((int)line.size() < min_len || (int)line.size() > max_len) continue;
                ++lines_seen;
                int L = (int)line.size();
                int T = L - 1;
                vector<uint8_t> ib(L - 1);
                for (int i = 0; i < T; ++i) ib[i] = (uint8_t)line[i];
                vector<float> inp_v((size_t)T * 8);
                for (int i = 0; i < T; ++i)
                    for (int k = 0; k < 8; ++k) inp_v[(size_t)i * 8 + k] = BIT_VAL[ib[i]][k];
                vector<int64_t> tb(T);
                for (int i = 0; i < T; ++i) tb[i] = (uint8_t)line[i + 1];
                Tensor h;
                {
                    torch::NoGradGuard ng;
                    AutoCast ac(use_amp);
                    auto inp = torch::from_blob(inp_v.data(), {1, T, 8},
                                                torch::TensorOptions().dtype(torch::kFloat32))
                                   .clone().to(dev);
                    h = model.encode_bits(inp);
                }
                auto tt = torch::from_blob(tb.data(), {T},
                                           torch::TensorOptions().dtype(torch::kInt64))
                              .clone().to(dev);
                int w = model.lex_write_full_definition(h, tt, policy);
                chunks_total += w;
                ++lines_done;
                if (lines_done % 100 == 0)
                    std::cout << "LEXICON_WRITE lines=" << lines_done
                              << " chunks=" << chunks_total
                              << " used=" << model.lex_used_count << "\n";
                if (w == 0 && policy == "reject" &&
                    model.lex_used_count >= cfg.lex_concepts) break;
            }
            save_checkpoint_file(path_out, model, nullptr, meta);
            std::cout << "LEXICON_WRITTEN lines=" << lines_done
                      << " chunks=" << chunks_total
                      << " used=" << model.lex_used_count
                      << " free=" << (cfg.lex_concepts - model.lex_used_count)
                      << " saved=" << path_out << "\n";
            return 0;
        }

        if (mode == "train") {
            ByteCorpus self_train, self_val, wn_train, wn_val;
            bool has_self_train = false, has_self_val = false;
            bool has_wn_train = false, has_wn_val = false;
            bool include_text = args.b("with-text", true) && !args.has("no-text");
            auto load_any = [&](const string& raw_key, const string& json_key,
                                const string& split_key, const string& def_split,
                                ByteCorpus& out, bool& has) {
                if (args.has(raw_key)) {
                    if (!out.load(args.get(raw_key)))
                        throw std::runtime_error("cannot load raw " + args.get(raw_key));
                    out.excl_lo = args.i("exclude-lo", 0);
                    out.excl_hi = args.i("exclude-hi", 0);
                    out.holdout = args.i("holdout", 0);
                    has = true;
                } else if (args.has(json_key)) {
                    vector<uint8_t> b;
                    load_jsonl_corpus(args.get(json_key), args.get(split_key, def_split),
                                      include_text, b);
                    out.from_bytes(b);
                    has = true;
                }
                if (has)
                    std::cout << "CORPUS " << raw_key << "/" << json_key
                              << " bytes=" << out.length << "\n";
            };
            if (args.has("wordnet-raw") && !args.has("wordnet-train-raw"))
                args.kv["wordnet-train-raw"] = args.get("wordnet-raw");
            load_any("self-train-raw", "self-train-jsonl", "self-train-split", "train",
                     self_train, has_self_train);
            load_any("self-val-raw", "self-val-jsonl", "self-val-split", "val,dev,test",
                     self_val, has_self_val);
            load_any("wordnet-train-raw", "wordnet-train-jsonl", "wordnet-train-split", "train",
                     wn_train, has_wn_train);
            if (args.has("wordnet-val-raw")) {
                if (!wn_val.load(args.get("wordnet-val-raw")))
                    throw std::runtime_error("cannot load wordnet val raw");
                has_wn_val = true;
                std::cout << "CORPUS wordnet-val raw bytes=" << wn_val.length << "\n";
            }

            BitFirstModel model(cfg, dev);
            AdamW opt(cfg.lr, cfg.weight_decay);
            if (resumed) {
                if (loaded.count("__meta")) meta.from_i64(loaded.at("__meta"));
                apply_loaded_weights(loaded, model, dev);
                opt.load_from_map(loaded, dev);
                loaded.clear();
                std::cout << "RESUMED " << args.get("resume")
                          << " global_step=" << meta.global_step
                          << " stage=" << meta.stage
                          << " stage_step=" << meta.stage_step << "\n";
                if (args.has("start-stage")) {
                    string ss = args.get("start-stage", "noise");
                    if (ss == "noise") { meta.stage = 0; meta.stage_step = 0; }
                    else if (ss == "self") { meta.stage = 1; meta.stage_step = 0; }
                    else if (ss == "alt") { meta.stage = 2; meta.stage_step = 0; }
                    else if (ss == "done") { meta.stage = 3; meta.stage_step = 0; }
                    std::cout << "STAGE_OVERRIDE " << ss << "\n";
                }
            } else {
                model.lex_rebuild_state();
                if (args.has("start-stage")) {
                    string ss = args.get("start-stage", "noise");
                    if (ss == "self") { meta.stage = 1; meta.stage_step = 0; }
                    else if (ss == "alt") { meta.stage = 2; meta.stage_step = 0; }
                    else if (ss == "done") { meta.stage = 3; meta.stage_step = 0; }
                    else { meta.stage = 0; meta.stage_step = 0; }
                }
            }
            auto pc = model_param_counts(model);
            std::cout << "PARAMS total=" << pc.first << " trainable=" << pc.second
                      << " lexicon=" << (cfg.use_lexicon ? 1 : 0)
                      << " lexicon_concepts=" << cfg.lex_concepts << "\n";
            if (pc.first > 500000000)
                throw std::runtime_error("parameter budget exceeded (>500M)");

            string out_path = args.get("out", "");
            auto save_now = [&]() {
                if (out_path.empty()) return;
                save_checkpoint_file(out_path, model, &opt, meta);
                std::cout << "SAVED " << out_path << " global_step=" << meta.global_step
                          << " stage=" << meta.stage << " stage_step=" << meta.stage_step
                          << "\n" << std::flush;
            };
            int patience = (int)args.i("patience", 2);
            auto eval_both = [&](const char* tag, int64_t step) -> std::pair<double, double> {
                int nseg = cfg.eval_segments;
                int seglen = std::min(cfg.eval_len, cfg.seq);
                double sb = -1.0, wb = -1.0;
                if (has_self_val)
                    sb = eval_corpus_bpb(model, self_val, nseg, seglen, dev, use_amp);
                if (has_wn_val)
                    wb = eval_corpus_bpb(model, wn_val, nseg, std::min(seglen, 512), dev, use_amp);
                std::cout << tag << " step=" << step
                          << " self_bpb=" << sb << " wordnet_bpb=" << wb
                          << "\n" << std::flush;
                if (sb > 0 && sb < meta.best_self_bpb) meta.best_self_bpb = sb;
                if (wb > 0 && wb < meta.best_wordnet_bpb) meta.best_wordnet_bpb = wb;
                return {sb, wb};
            };
            std::mt19937_64 rng((uint64_t)cfg.seed + 101 + (uint64_t)meta.global_step);
            std::cout << std::setprecision(6);
            double t_start = now_s();

            // Stage 0: from-noise bit-reversal mirroring
            if (meta.stage == 0) {
                int maxs = cfg.stage1_max_steps;
                int start = (int)std::min<int64_t>(meta.stage_step, maxs);
                double ema_bit = meta.stage1_bit_acc, ema_exact = meta.stage1_exact_acc;
                bool done = false;
                for (int si = start; si < maxs; ++si) {
                    auto b = make_noise_mirror_batch(cfg.batch, cfg.seq, dev, rng);
                    int warm = std::min(20, std::max(1, maxs));
                    double lr = (double)cfg.stage1_lr *
                                std::min(1.0, (double)(si + 1) / (double)warm);
                    opt.lr = (float)lr;
                    double loss_bpb = 0.0, bit_acc = 0.0, exact_acc = 0.0, gn = 0.0;
                    bool ok = train_one_step(model, opt, b, cfg, use_amp, loss_bpb,
                                             &bit_acc, &exact_acc, &gn);
                    if (!ok) {
                        std::cout << "S1_SKIP_NONFINITE step=" << (si + 1) << "\n";
                        continue;
                    }
                    meta.global_step++; meta.stage_step = si + 1;
                    if (si == 0) { ema_bit = bit_acc; ema_exact = exact_acc; }
                    else { ema_bit = 0.8 * ema_bit + 0.2 * bit_acc;
                           ema_exact = 0.8 * ema_exact + 0.2 * exact_acc; }
                    bool hit = bit_acc >= cfg.stage1_bit_acc &&
                               exact_acc >= cfg.stage1_exact_acc;
                    if (si % std::max(1, cfg.log_every) == 0 || hit || si == maxs - 1) {
                        std::cout << "S1 step=" << (si + 1)
                                  << " loss_bpb=" << loss_bpb
                                  << " bit_acc=" << bit_acc
                                  << " exact_acc=" << exact_acc
                                  << " ema_bit=" << ema_bit
                                  << " ema_exact=" << ema_exact
                                  << " lr=" << lr << " grad_norm=" << gn
                                  << " sec=" << (now_s() - t_start) << "\n" << std::flush;
                    }
                    if (cfg.save_every > 0 && (si + 1) % cfg.save_every == 0) save_now();
                    if ((si + 1) % std::max(1, cfg.stage1_check_every) == 0 && hit) {
                        done = true;
                        meta.stage1_bit_acc = (float)bit_acc;
                        meta.stage1_exact_acc = (float)exact_acc;
                        meta.stage = 1; meta.stage_step = 0;
                        std::cout << "STAGE1_MIRRORING_ACHIEVED steps=" << (si + 1)
                                  << " bit_acc=" << bit_acc
                                  << " exact_acc=" << exact_acc
                                  << " ema_bit=" << ema_bit
                                  << " ema_exact=" << ema_exact << "\n" << std::flush;
                        save_now();
                        break;
                    }
                }
                if (!done) {
                    meta.stage1_bit_acc = (float)ema_bit;
                    meta.stage1_exact_acc = (float)ema_exact;
                    meta.stage = 1; meta.stage_step = 0;
                    std::cout << "S1_MAX_NO_THRESHOLD steps=" << maxs
                              << " ema_bit=" << ema_bit << " ema_exact=" << ema_exact
                              << "\n" << std::flush;
                    save_now();
                }
            }

            // Stage 1: self corpus training (regularized, best-val checkpoint)
            if (meta.stage == 1) {
                if (cfg.self_steps > 0 && !has_self_train)
                    throw std::runtime_error("self training corpus required for stage self");
                int total = cfg.self_steps;
                int start = (int)std::min<int64_t>(meta.stage_step, total);
                double stage_best = 1e9;
                int no_improve = 0;
                std::map<string, Tensor> stage_best_w;
                bool stopped = false;
                for (int si = start; si < total; ++si) {
                    opt.lr = (float)lr_schedule(si, total, cfg.warmup, cfg.lr, cfg.min_lr);
                    auto b = make_corpus_batch(self_train, cfg.batch, cfg.seq, dev, rng);
                    double loss_bpb = 0.0, gn = 0.0;
                    bool ok = train_one_step(model, opt, b, cfg, use_amp, loss_bpb,
                                             nullptr, nullptr, &gn);
                    if (!ok) {
                        std::cout << "S2_SKIP_NONFINITE step=" << (si + 1) << "\n";
                        continue;
                    }
                    meta.global_step++; meta.stage_step = si + 1;
                    if (si % std::max(1, cfg.log_every) == 0 || si == total - 1) {
                        std::cout << "S2 step=" << (si + 1)
                                  << " loss_bpb=" << loss_bpb
                                  << " lr=" << opt.lr << " grad_norm=" << gn
                                  << " sec=" << (now_s() - t_start) << "\n" << std::flush;
                    }
                    if (cfg.eval_every > 0 &&
                        ((si + 1) % cfg.eval_every == 0 || si == total - 1)) {
                        auto ev = eval_both("EVAL2", meta.global_step);
                        double sb = ev.first;
                        if (sb > 0) {
                            if (sb < stage_best - 1e-4) {
                                stage_best = sb;
                                stage_best_w = clone_model_weights(model);
                                no_improve = 0;
                            } else {
                                ++no_improve;
                            }
                            if ((si + 1) >= 200 && no_improve >= patience) {
                                stopped = true;
                                std::cout << "SELF_EARLY_STOP step=" << (si + 1)
                                          << " best_self_bpb=" << stage_best << "\n"
                                          << std::flush;
                                break;
                            }
                        }
                    }
                    if (cfg.save_every > 0 && (si + 1) % cfg.save_every == 0) save_now();
                }
                if (!stage_best_w.empty()) {
                    restore_model_weights(model, stage_best_w);
                    opt.m.clear(); opt.v.clear(); opt.step = 0;
                    std::cout << "RESTORED_BEST_SELF self_bpb=" << stage_best << "\n"
                              << std::flush;
                    eval_both("SELF_BEST_EVAL", meta.global_step);
                }
                int done_steps = (int)meta.stage_step;
                meta.stage = 2; meta.stage_step = 0;
                std::cout << "STAGE2_SELF_DONE steps=" << done_steps
                          << " requested=" << total
                          << (stopped ? " early_stopped=1" : "")
                          << " self_bpb=" << meta.best_self_bpb
                          << " wordnet_bpb=" << meta.best_wordnet_bpb << "\n" << std::flush;
                save_now();
            }

            // Stage 2: alternating self / WordNet training blocks
            if (meta.stage == 2) {
                int total = cfg.alt_steps;
                if (total > 0 && (!has_self_train || !has_wn_train))
                    throw std::runtime_error("both self and wordnet training corpora required for alt stage");
                int start = (int)std::min<int64_t>(meta.stage_step, total);
                int every = std::max(1, cfg.alt_every);
                float alt_lr = args.has("alt-lr") ? args.f("alt-lr", cfg.lr)
                                                  : cfg.lr * 0.6f;
                float alt_min_lr = args.has("alt-min-lr")
                                       ? args.f("alt-min-lr", alt_lr * 0.1f)
                                       : alt_lr * 0.1f;
                double alt_best = 1e9;
                int alt_no_improve = 0;
                std::map<string, Tensor> alt_best_w;
                bool alt_stopped = false;
                float alt_replay = args.f("alt-replay", 0.0f);
                alt_replay = std::max(0.0f, std::min(0.9f, alt_replay));
                for (int si = start; si < total; ++si) {
                    int block = si / every;
                    bool is_wn = ((block + (cfg.alt_start == 0 ? 0 : 1)) % 2 == 0);
                    const ByteCorpus& corp = is_wn ? wn_train : self_train;
                    const ByteCorpus& other = is_wn ? self_train : wn_train;
                    const char* phase = is_wn ? "wordnet" : "self";
                    if (si % every == 0)
                        std::cout << "ALT_BLOCK step=" << (si + 1) << " phase=" << phase
                                  << " replay=" << alt_replay
                                  << "\n" << std::flush;
                    opt.lr = (float)lr_schedule(si, total, std::min(cfg.warmup, 50),
                                                alt_lr, alt_min_lr);
                    BitBatch b = (alt_replay > 0.0f)
                                     ? make_mixed_corpus_batch(corp, other,
                                                               1.0 - (double)alt_replay,
                                                               cfg.batch, cfg.seq, dev, rng)
                                     : make_corpus_batch(corp, cfg.batch, cfg.seq, dev, rng);
                    double loss_bpb = 0.0, gn = 0.0;
                    bool ok = train_one_step(model, opt, b, cfg, use_amp, loss_bpb,
                                             nullptr, nullptr, &gn);
                    if (!ok) {
                        std::cout << "S3_SKIP_NONFINITE step=" << (si + 1)
                                  << " phase=" << phase << "\n";
                        continue;
                    }
                    meta.global_step++; meta.stage_step = si + 1;
                    if (si % std::max(1, cfg.log_every) == 0 || si == total - 1) {
                        std::cout << "S3 step=" << (si + 1) << " phase=" << phase
                                  << " loss_bpb=" << loss_bpb
                                  << " lr=" << opt.lr << " grad_norm=" << gn
                                  << " sec=" << (now_s() - t_start) << "\n" << std::flush;
                    }
                    if (cfg.eval_every > 0 &&
                        ((si + 1) % cfg.eval_every == 0 || si == total - 1)) {
                        auto ev = eval_both("EVAL3", meta.global_step);
                        double sb = ev.first, wb = ev.second;
                        double bal = (sb > 0 && wb > 0) ? 0.5 * (sb + wb)
                                                        : (sb > 0 ? sb : wb);
                        if (bal > 0) {
                            if (bal < alt_best - 1e-4) {
                                alt_best = bal;
                                alt_best_w = clone_model_weights(model);
                                alt_no_improve = 0;
                                std::cout << "ALT_BEST balanced=" << bal
                                          << " self_bpb=" << sb
                                          << " wordnet_bpb=" << wb << "\n"
                                          << std::flush;
                            } else {
                                ++alt_no_improve;
                            }
                            if ((si + 1) >= 400 && alt_no_improve >= patience) {
                                alt_stopped = true;
                                std::cout << "ALT_EARLY_STOP step=" << (si + 1)
                                          << " best_balanced=" << alt_best << "\n"
                                          << std::flush;
                                break;
                            }
                        }
                    }
                    if (cfg.save_every > 0 && (si + 1) % cfg.save_every == 0) save_now();
                }
                if (!alt_best_w.empty()) {
                    restore_model_weights(model, alt_best_w);
                    opt.m.clear(); opt.v.clear(); opt.step = 0;
                    std::cout << "RESTORED_BEST_ALT balanced=" << alt_best << "\n"
                              << std::flush;
                }
                int alt_done_steps = (int)meta.stage_step;
                meta.stage = 3; meta.stage_step = 0;
                auto fev = eval_both("FINAL_EVAL", meta.global_step);
                if (fev.first > 0) meta.best_self_bpb = fev.first;
                if (fev.second > 0) meta.best_wordnet_bpb = fev.second;
                std::cout << "STAGE3_ALT_DONE steps=" << alt_done_steps
                          << " requested=" << total
                          << (alt_stopped ? " early_stopped=1" : "")
                          << " self_bpb=" << fev.first
                          << " wordnet_bpb=" << fev.second << "\n" << std::flush;
                save_now();
            }
            if (meta.stage == 3) {
                std::cout << "TRAINING_DONE global_step=" << meta.global_step
                          << " best_self_bpb=" << meta.best_self_bpb
                          << " best_wordnet_bpb=" << meta.best_wordnet_bpb
                          << " elapsed_sec=" << (now_s() - t_start) << "\n";
            }
            return 0;
        }

        std::cerr << "unknown mode " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR " << e.what() << "\n";
        return 1;
    }
}

int main(int argc, char** argv) {
    init_bit_tables();
    return run_main(argc, argv);
}
