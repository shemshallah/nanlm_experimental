// Combined char n-gram + word prefix/bigram/trigram probe on train_calib.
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
static inline double log2d(double x) { return log(x) * 1.4426950408889634074; }
static inline bool is_sep(uint8_t c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

struct CT { vector<int> qid; vector<uint32_t> counts; vector<int> tot, dist; int nk = 0; };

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
            if (tok_len < KMAX) { cur = cur * 257ULL + (uint64_t)c + 1ULL; tok_len++; }
        }
    }
    inline bool key_prefix(uint64_t& key, long long& start) const {
        if (tok_len == 0) return false;
        key = cur; start = cur_start; return true;
    }
    inline bool key_bigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1) return false;
        key = mix64(prev1 + 0x517cc1b727220a95ULL) ^ (mix64(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2)));
        start = has_prev1 ? prev1_start : cur_start;
        return true;
    }
    inline bool key_trigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2) return false;
        uint64_t h2 = mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = mix64(h2 ^ (h1 * 0x9e3779b97f4a7c15ULL) ^ (h0 + ((h2 << 7) ^ (h1 >> 3))));
        start = has_prev2 ? prev2_start : (has_prev1 ? prev1_start : cur_start);
        return true;
    }
};

static void build_table_counts(const vector<uint8_t>& corpus, long long limit, int N, int T,
                               const vector<uint64_t>& qkeys, const vector<uint8_t>& qvalid,
                               CT& ct) {
    int NB = N * T;
    ct.qid.assign(NB, -1);
    unordered_map<uint64_t, int> mp; mp.reserve(NB * 2);
    for (int idx = 0; idx < NB; idx++) {
        if (!qvalid[idx]) continue;
        uint64_t key = qkeys[idx];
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
            // type supplied via qkeys? caller sets per type externally; here unused
            (void)valid; (void)key; (void)start;
            st.step(corpus[pos], pos);
        }
    }
}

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
    double t0 = omp_get_wtime();

    // ---- char order queries ----
    vector<int> orders = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,32};
    int NO = orders.size();
    vector<vector<uint64_t>> ckeys(NO, vector<uint64_t>(NB, 0));
    vector<vector<uint8_t>> cvalid(NO, vector<uint8_t>(NB, 0));
    vector<uint64_t> pow257(64); pow257[0] = 1; for (int i = 1; i < 64; i++) pow257[i] = pow257[i-1] * 257ULL;
    for (int oi = 0; oi < NO; oi++) {
        int L = orders[oi];
        for (int b = 0; b < B; b++) {
            const uint8_t* s = &calib[(size_t)b * T];
            uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                ckeys[oi][(size_t)b * T + i] = h; cvalid[oi][(size_t)b * T + i] = 1;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
    }
    vector<CT> CO(NO);
    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < NO; oi++) {
        int L = orders[oi];
        CT ct; int NB = B * T;
        ct.qid.assign(NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve(NB * 2);
        for (int idx = 0; idx < NB; idx++) {
            if (!cvalid[oi][idx]) continue;
            uint64_t key = ckeys[oi][idx];
            auto it = mp.find(key); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
            ct.qid[idx] = id;
        }
        int nk = (int)mp.size(); ct.nk = nk; ct.counts.assign((size_t)nk * 256, 0);
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)(mix64(x) & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
            for (long long pos = L; pos < limit; pos++) {
                bool bad = (pos >= EX_LO && (pos - L) < EX_HI);
                if (!bad) {
                    uint32_t x = bh(h);
                    if (bloom[x >> 6] & (1ULL << (x & 63))) {
                        auto it = mp.find(h);
                        if (it != mp.end()) ct.counts[(size_t)it->second * 256 + corpus[pos]]++;
                    }
                }
                if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
            }
        }
        ct.tot.assign(nk, 0); ct.dist.assign(nk, 0);
        for (int id = 0; id < nk; id++) {
            uint32_t* cnt = &ct.counts[(size_t)id * 256]; uint32_t tot = 0; int dist = 0;
            for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
            ct.tot[id] = (int)tot; ct.dist[id] = dist;
        }
        CO[oi] = std::move(ct);
    }
    fprintf(stderr, "char counts %.1fs\n", omp_get_wtime() - t0);

    // ---- word tables ----
    vector<vector<uint64_t>> wkeys(3, vector<uint64_t>(NB, 0));
    vector<vector<uint8_t>> wvalid(3, vector<uint8_t>(NB, 0));
    for (int b = 0; b < B; b++) {
        WState st;
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i; uint64_t key; long long start;
            if (st.key_prefix(key, start)) { wkeys[0][idx] = key; wvalid[0][idx] = 1; }
            if (st.key_bigram(key, start)) { wkeys[1][idx] = key; wvalid[1][idx] = 1; }
            if (st.key_trigram(key, start)) { wkeys[2][idx] = key; wvalid[2][idx] = 1; }
            st.step(calib[idx], i);
        }
    }
    vector<CT> WT(3);
    #pragma omp parallel for schedule(dynamic)
    for (int ti = 0; ti < 3; ti++) {
        CT ct; int NB = B * T;
        ct.qid.assign(NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve(NB * 2);
        for (int idx = 0; idx < NB; idx++) {
            if (!wvalid[ti][idx]) continue;
            uint64_t key = wkeys[ti][idx];
            auto it = mp.find(key); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
            ct.qid[idx] = id;
        }
        int nk = (int)mp.size(); ct.nk = nk; ct.counts.assign((size_t)nk * 256, 0);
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
            uint32_t* cnt = &ct.counts[(size_t)id * 256]; uint32_t tot = 0; int dist = 0;
            for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
            ct.tot[id] = (int)tot; ct.dist[id] = dist;
        }
        WT[ti] = std::move(ct);
    }
    fprintf(stderr, "word counts %.1fs\n", omp_get_wtime() - t0);

    auto eval_probs = [&](const vector<array<float,256>>& probs) {
        double nll = 0.0; long long n = 0;
        for (int b = 0; b < B; b++) for (int i = 1; i < T; i++) {
            size_t idx = (size_t)b * T + i; const float* p = probs[idx].data();
            double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v + 1] = cs[v] + (double)p[v];
            int y = calib[idx]; int pfx = 0;
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width;
                int mid = lo + (width >> 1), hi = lo + width;
                double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                double full = log(p1 / (1.0 - p1)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                double pbit = full >= 0 ? 1.0 / (1.0 + exp(-full)) : exp(full) / (1.0 + exp(full));
                int yb = (y >> (7 - bit)) & 1; double py = yb ? pbit : (1.0 - pbit);
                nll += -log2d(max(py, 1e-12)); n++; pfx = (pfx << 1) | yb;
            }
        }
        return nll / n * 8.0;
    };
    vector<array<float,256>> base_probs(NB);
    vector<float> unigram(256);
    {
        vector<double> ug(256, 0.5);
        for (long long pos = 0; pos < limit; pos++) { if (pos >= EX_LO && pos < EX_HI) continue; ug[corpus[pos]] += 1.0; }
        double s = 0; for (double v : ug) s += v;
        for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / s);
    }
    auto build_char_base = [&](double wb_c, double dir_a) {
        for (int b = 0; b < B; b++) for (int i = 1; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            auto& p = base_probs[idx];
            for (int v = 0; v < 256; v++) p[v] = 1.0f / 256.0f;
            for (int oi = 0; oi < NO; oi++) {
                const CT& ct = CO[oi]; int id = ct.qid[idx]; if (id < 0) continue;
                int tot = ct.tot[id]; if (tot == 0) continue; int dist = ct.dist[id];
                const uint32_t* cnt = &ct.counts[(size_t)id * 256];
                double al = wb_c > 0 ? wb_c * dist : dir_a;
                double inv = 1.0 / (tot + al);
                for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
            }
        }
    };
    auto run_hybrid = [&](const string& name, double wb_c, double a_p, double a_b, double a_t, double wb_word, bool dump = false) {
        vector<array<float,256>> probs = base_probs;
        for (int b = 0; b < B; b++) for (int i = 1; i < T; i++) {
            size_t idx = (size_t)b * T + i; auto& p = probs[idx];
            for (int ti = 0; ti < 3; ti++) {
                double al = ti == 0 ? a_p : (ti == 1 ? a_b : a_t);
                if (al <= 0) continue;
                const CT& ct = WT[ti]; int id = ct.qid[idx]; if (id < 0) continue;
                int tot = ct.tot[id]; if (tot == 0) continue; int dist = ct.dist[id];
                const uint32_t* cnt = &ct.counts[(size_t)id * 256];
                double a = wb_word > 0 ? wb_word * dist : al;
                double inv = 1.0 / (tot + a);
                for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + a * p[v]) * inv);
            }
        }
        double v = eval_probs(probs);
        printf("%-44s %.6f\n", name.c_str(), v); fflush(stdout);
        if (dump) {
            vector<float> out((size_t)NB * 8, 0.0f);
            for (int b = 0; b < B; b++) for (int i = 1; i < T; i++) {
                size_t idx = (size_t)b * T + i; const float* p = probs[idx].data();
                double cs[257]; cs[0] = 0; for (int k = 0; k < 256; k++) cs[k+1] = cs[k] + (double)p[k];
                int y = calib[idx]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-12) / (m0 + m1 + 2e-12);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out[idx*8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            string fn = "/home/ubuntu/data/hybrid_probe_" + name + ".f32";
            ofstream fo(fn, ios::binary); fo.write((char*)out.data(), out.size() * sizeof(float));
        }
    };
    for (double c : {8.0, 16.0, 32.0, 64.0}) {
        build_char_base(c, 0);
        run_hybrid("char_wb" + to_string(c), c, 0, 0, 0, 0);
    }
    build_char_base(16.0, 0);
    double best = 9.0; string bestname;
    for (double ap : {2.0, 5.0, 10.0, 20.0, 50.0}) {
        for (double ab : {0.0, 5.0, 10.0, 20.0, 50.0}) {
            for (double at : {0.0, 10.0, 20.0, 50.0}) {
                char buf[128]; snprintf(buf, sizeof(buf), "hyb_a%.0f_%.0f_%.0f", ap, ab, at);
                // capture via manual eval? run_hybrid prints; also track by return? just print all ~100 lines
                run_hybrid(buf, 16.0, ap, ab, at, 0);
            }
        }
    }
    build_char_base(16.0, 0);
    run_hybrid("hyb_dump_best_a5_20_50", 16.0, 5.0, 20.0, 50.0, 0, true);
    return 0;
}
