// Standalone diagnostic: word/prefix corpus count model on fixed train_calib.
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

static const long long EX_LO = 17500000LL;
static const long long EX_HI = 17508192LL;
static const long long HOLDOUT = 2000000LL;
static const int B = 4, T = 2048, NB = B * T;
static const int KMAX = 24;

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline bool is_sep(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
static inline double log2d(double x) { return log(x) * 1.4426950408889634074; }

struct WState {
    uint64_t cur = 0, prev1 = 0, prev2 = 0;
    int tok_len = 0;
    long long cur_start = 0, prev1_start = 0, prev2_start = 0;
    bool has_prev1 = false, has_prev2 = false;
    inline void step(uint8_t c, long long pos) {
        if (is_sep(c)) {
            if (tok_len > 0) {
                prev2 = prev1; prev2_start = prev1_start; has_prev2 = has_prev1;
                prev1 = cur; prev1_start = cur_start; has_prev1 = true;
                cur = 0; tok_len = 0;
            }
        } else {
            if (tok_len == 0) cur_start = pos;
            if (tok_len < KMAX) cur = cur * 257ULL + (uint64_t)c + 1ULL;
            if (tok_len < KMAX) tok_len++;
        }
    }
    inline bool key_prefix(uint64_t& key, long long& start) const {
        if (tok_len == 0) return false;
        key = cur; start = cur_start; return true;
    }
    inline bool key_bigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1) return false;
        key = mix64(prev1 + 0x517cc1b727220a95ULL) ^ (mix64(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2)));
        start = has_prev1 ? min(prev1_start, cur_start) : cur_start;
        if (!has_prev1) start = cur_start;
        return true;
    }
    inline bool key_trigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2) return false;
        uint64_t h2 = mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = mix64(h2 ^ (h1 * 0x9e3779b97f4a7c15ULL) ^ (h0 + ((h2 << 7) ^ (h1 >> 3))));
        start = has_prev2 ? min(prev2_start, has_prev1 ? prev1_start : cur_start) : (has_prev1 ? prev1_start : cur_start);
        return true;
    }
};

struct CountTable {
    vector<int> qid;        // [NB], -1 invalid
    vector<uint32_t> counts; // [nk*256]
    vector<int> tot, dist;
    int nk = 0;
};

int main(int argc, char** argv) {
    string corpus_path = argc > 1 ? argv[1] : "/home/ubuntu/data/v3data/wiki.train.raw";
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) { fprintf(stderr, "open fail\n"); return 1; }
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    vector<uint8_t> calib(NB);
    { ifstream fq("/home/ubuntu/data/calib.bin", ios::binary); fq.read((char*)calib.data(), NB); }
    long long limit = clen - HOLDOUT;

    // Build query key arrays for 3 context types.
    vector<vector<uint64_t>> qkeys(3, vector<uint64_t>(NB, 0));
    vector<vector<uint8_t>> qvalid(3, vector<uint8_t>(NB, 0));
    for (int b = 0; b < B; b++) {
        WState st;
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            uint64_t key; long long start;
            if (st.key_prefix(key, start)) { qkeys[0][idx] = key; qvalid[0][idx] = 1; }
            if (st.key_bigram(key, start)) { qkeys[1][idx] = key; qvalid[1][idx] = 1; }
            if (st.key_trigram(key, start)) { qkeys[2][idx] = key; qvalid[2][idx] = 1; }
            st.step(calib[idx], i);
        }
    }
    vector<CountTable> CT(3);
    double t0 = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (int ti = 0; ti < 3; ti++) {
        CountTable ct;
        ct.qid.assign(NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve(NB * 2);
        for (int idx = 0; idx < NB; idx++) {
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
            auto bh = [&](uint64_t x) { return (uint32_t)(mix64(x) & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            WState st;
            for (long long pos = 0; pos < limit; pos++) {
                uint64_t key; long long start = pos; bool valid = false;
                if (ti == 0) valid = st.key_prefix(key, start);
                else if (ti == 1) valid = st.key_bigram(key, start);
                else valid = st.key_trigram(key, start);
                if (valid) {
                    bool bad = (pos >= EX_LO && start < EX_HI);
                    if (!bad) {
                        uint32_t x = bh(key);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(key);
                            if (it != mp.end()) ct.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                }
                st.step(corpus[pos], pos);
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
    fprintf(stderr, "word counts built in %.1fs (keys %d %d %d)\n", omp_get_wtime() - t0,
            CT[0].nk, CT[1].nk, CT[2].nk);

    auto eval_probs = [&](const vector<vector<float>>& probs) {
        double nll = 0.0; long long n = 0;
        for (int b = 0; b < B; b++) {
            for (int i = 1; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                const float* p = &probs[idx][0];
                double cs[257]; cs[0] = 0;
                for (int v = 0; v < 256; v++) cs[v + 1] = cs[v] + (double)p[v];
                int y = calib[idx]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7;
                    if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0;
                    if (full > 8.0) full = 8.0;
                    double pbit = full >= 0 ? 1.0 / (1.0 + exp(-full)) : exp(full) / (1.0 + exp(full));
                    int yb = (y >> (7 - bit)) & 1;
                    double py = yb ? pbit : (1.0 - pbit);
                    nll += -log2d(max(py, 1e-12));
                    n++;
                    pfx = (pfx << 1) | yb;
                }
            }
        }
        return nll / n * 8.0;
    };

    vector<float> unigram(256);
    {
        vector<double> ug(256, 0.5);
        for (long long pos = 0; pos < limit; pos++) {
            if (pos >= EX_LO && pos < EX_HI) continue;
            ug[corpus[pos]] += 1.0;
        }
        double s = 0; for (double v : ug) s += v;
        for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / s);
    }
    auto run_scheme = [&](const string& name, vector<pair<int,int>> steps, double param, int prior, bool dump = false) {
        // steps: list of (type index 0/1/2, kind 0=dirichlet 1=WB)
        vector<vector<float>> probs(NB, vector<float>(256));
        for (int b = 0; b < B; b++) {
            for (int i = 1; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                float* p = probs[idx].data();
                if (prior == 0) for (int v = 0; v < 256; v++) p[v] = 1.0f / 256.0f;
                else for (int v = 0; v < 256; v++) p[v] = unigram[v];
                for (auto [ti, kind] : steps) {
                    const CountTable& ct = CT[ti];
                    int id = ct.qid[idx]; if (id < 0) continue;
                    int tot = ct.tot[id]; if (tot == 0) continue;
                    int dist = ct.dist[id];
                    const uint32_t* cnt = &ct.counts[(size_t)id * 256];
                    double al = kind == 1 ? param * dist : param;
                    double inv = 1.0 / (tot + al);
                    for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
                }
            }
        }
        double v = eval_probs(probs);
        printf("%-40s %.6f\n", name.c_str(), v); fflush(stdout);
        if (dump) {
            // dump bit logits like runtime up to +-8 for positions 0..T-1
            vector<float> out((size_t)NB * 8, 0.0f);
            for (int b = 0; b < B; b++) for (int i = 1; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                const float* p = probs[idx].data();
                double cs[257]; cs[0] = 0;
                for (int v = 0; v < 256; v++) cs[v + 1] = cs[v] + (double)p[v];
                int y = calib[idx]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-12) / (m0 + m1 + 2e-12);
                    if (p1 < 1e-7) p1 = 1e-7;
                    if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0;
                    if (full > 8.0) full = 8.0;
                    out[(idx * 8) + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            string fn = "/home/ubuntu/data/word_probe_" + name + ".f32";
            ofstream fo(fn, ios::binary); fo.write((char*)out.data(), out.size() * sizeof(float));
        }
    };
    run_scheme("prefix_a1", {{0,0}}, 1.0, 1);
    run_scheme("prefix_a5", {{0,0}}, 5.0, 1);
    run_scheme("prefix_a20", {{0,0}}, 20.0, 1);
    run_scheme("prefix_wb1", {{0,1}}, 1.0, 1);
    run_scheme("prefix_wb4", {{0,1}}, 4.0, 1);
    run_scheme("prefix_wb16", {{0,1}}, 16.0, 1);
    run_scheme("prefix_bigram_a1", {{0,0},{1,0}}, 1.0, 1);
    run_scheme("prefix_bigram_a5", {{0,0},{1,0}}, 5.0, 1);
    run_scheme("prefix_bigram_a20", {{0,0},{1,0}}, 20.0, 1);
    run_scheme("prefix_bigram_wb4", {{0,1},{1,1}}, 4.0, 1);
    run_scheme("bigram_only_a1", {{1,0}}, 1.0, 1);
    run_scheme("bigram_only_a5", {{1,0}}, 5.0, 1);
    run_scheme("trigram_only_a1", {{2,0}}, 1.0, 1);
    run_scheme("prefix_bigram_trigram_a1", {{0,0},{1,0},{2,0}}, 1.0, 1);
    run_scheme("prefix_bigram_trigram_a5", {{0,0},{1,0},{2,0}}, 5.0, 1);
    run_scheme("prefix_bigram_trigram_wb2", {{0,1},{1,1},{2,1}}, 2.0, 1);
    run_scheme("prefix_bigram_trigram_wb8", {{0,1},{1,1},{2,1}}, 8.0, 1);
    run_scheme("pb_a5_dump", {{0,0},{1,0}}, 5.0, 1, true);
    run_scheme("pbt_wb4_dump", {{0,1},{1,1},{2,1}}, 4.0, 1, true);
    run_scheme("prefix_wb4_dump", {{0,1}}, 4.0, 1, true);
    return 0;
}
