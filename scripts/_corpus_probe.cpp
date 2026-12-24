// Standalone diagnostic: query-conditional corpus count model on fixed train_calib.
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;

static const long long EX_LO = 17500000LL;
static const long long EX_HI = 17508192LL;
static const long long HOLDOUT = 2000000LL;
static const int B = 4, T = 2048, NB = B * T;

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline double log2d(double x) { return log(x) * 1.4426950408889634074; }

struct OrderCounts {
    int L;
    vector<int> qid;
    vector<uint32_t> counts;
    vector<int> tot, dist;
    int nk;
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
    vector<int> orders = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,32,48,64};
    int NO = orders.size();
    vector<OrderCounts> OCs(NO);
    double t_start = omp_get_wtime();
    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < NO; oi++) {
        int L = orders[oi];
        OrderCounts oc; oc.L = L; oc.qid.assign(NB, -1); oc.nk = 0;
        unordered_map<uint64_t, int> mp;
        mp.reserve(NB * 2);
        vector<uint64_t> pow257(L);
        pow257[0] = 1;
        for (int i = 1; i < L; i++) pow257[i] = pow257[i-1] * 257ULL;
        for (int b = 0; b < B; b++) {
            const uint8_t* s = &calib[(size_t)b * T];
            uint64_t h = 0;
            for (int i = 0; i < L && i < T; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
                oc.qid[(size_t)b * T + i] = id;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); oc.nk = nk;
        oc.counts.assign((size_t)nk * 256, 0);
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)(mix64(x) & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            if (limit > L) {
                uint64_t h = 0;
                for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= EX_LO && (pos - L) < EX_HI);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) oc.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                    if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
                }
            }
        }
        oc.tot.assign(nk, 0); oc.dist.assign(nk, 0);
        for (int id = 0; id < nk; id++) {
            uint32_t* cnt = &oc.counts[(size_t)id * 256];
            uint32_t tot = 0; int dist = 0;
            for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
            oc.tot[id] = (int)tot; oc.dist[id] = dist;
        }
        OCs[oi] = std::move(oc);
    }
    fprintf(stderr, "counts built in %.1fs\n", omp_get_wtime() - t_start);

    // exact runtime-equivalent bit BPB with logit clamp +-8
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
        return nll / n;
    };

    auto run_scheme = [&](const string& name, const vector<int>& ls, int kind, double param, int prior) {
        vector<vector<float>> probs(NB, vector<float>(256));
        // unigram distribution
        static vector<float> unigram;
        if (unigram.empty()) {
            vector<double> ug(256, 0.5);
            for (long long pos = 0; pos < limit; pos++) {
                if (pos >= EX_LO && pos < EX_HI) continue;
                ug[corpus[pos]] += 1.0;
            }
            double s = 0; for (double v : ug) s += v;
            unigram.resize(256); for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / s);
        }
        vector<int> idxs;
        for (int L : ls) {
            for (int i = 0; i < NO; i++) if (orders[i] == L) { idxs.push_back(i); break; }
        }
        for (int b = 0; b < B; b++) {
            for (int i = 1; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                float* p = probs[idx].data();
                if (prior == 0) for (int v = 0; v < 256; v++) p[v] = 1.0f / 256.0f;
                else for (int v = 0; v < 256; v++) p[v] = unigram[v];
                for (int oi : idxs) {
                    const OrderCounts& oc = OCs[oi];
                    int id = oc.qid[idx]; if (id < 0) continue;
                    int tot = oc.tot[id]; if (tot == 0) continue;
                    int dist = oc.dist[id];
                    const uint32_t* cnt = &oc.counts[(size_t)id * 256];
                    if (kind == 0) {
                        double al = param;
                        double inv = 1.0 / (tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
                    } else if (kind == 1) { // Witten-Bell
                        double al = param * dist;
                        double inv = 1.0 / (tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
                    } else { // absolute discounting KN-style
                        double D = param;
                        double mass = D * dist / (double)tot;
                        double inv = 1.0 / (double)tot;
                        for (int v = 0; v < 256; v++) {
                            double a = cnt[v] > D ? cnt[v] - D : 0.0;
                            p[v] = (float)(a * inv + mass * p[v]);
                        }
                    }
                }
            }
        }
        printf("%-36s %.6f\n", name.c_str(), eval_probs(probs));
        fflush(stdout);
    };
    auto cs = [](initializer_list<int> l) { return vector<int>(l); };
    run_scheme("old_a1", cs({2,4,6,8,10,12,16}), 0, 1.0, 0);
    run_scheme("old_a2", cs({2,4,6,8,10,12,16}), 0, 2.0, 0);
    run_scheme("old_a5", cs({2,4,6,8,10,12,16}), 0, 5.0, 0);
    run_scheme("old_a10", cs({2,4,6,8,10,12,16}), 0, 10.0, 0);
    run_scheme("old_a20", cs({2,4,6,8,10,12,16}), 0, 20.0, 0);
    // cumulative old chain to find effect of each added order
    vector<int> cur;
    for (int L : {2,4,6,8,10,12,16}) {
        cur.push_back(L);
        run_scheme("cum_old_" + to_string(L) + "_a5", cur, 0, 5.0, 0);
    }
    cur.clear();
    for (int L = 1; L <= 16; L++) {
        cur.push_back(L);
        if (L <= 8 || L % 2 == 0)
            run_scheme("cum_1to" + to_string(L) + "_a5", cur, 0, 5.0, 0);
    }
    vector<int> dense = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    for (double a : {1.0, 2.0, 5.0, 10.0, 20.0, 40.0})
        run_scheme("dense16_a" + to_string(a), dense, 0, a, 0);
    for (double c : {0.5, 1.0, 2.0, 4.0, 8.0})
        run_scheme("dense16_wb_c" + to_string(c), dense, 1, c, 0);
    for (double D : {0.25, 0.5, 0.75, 1.0})
        run_scheme("dense16_kn_D" + to_string(D), dense, 2, D, 0);
    vector<int> dense_long = dense; dense_long.push_back(20); dense_long.push_back(24); dense_long.push_back(32);
    for (double a : {5.0, 10.0, 20.0, 40.0})
        run_scheme("denselong_a" + to_string(a), dense_long, 0, a, 0);
    for (double c : {4.0, 8.0, 16.0})
        run_scheme("denselong_wb_c" + to_string(c), dense_long, 1, c, 0);
    for (double D : {0.5, 1.0})
        run_scheme("denselong_kn_D" + to_string(D), dense_long, 2, D, 0);
    vector<int> old_long = {2,4,6,8,10,12,16,20,24,32,48,64};
    for (double a : {2.0, 5.0, 10.0})
        run_scheme("oldlong_a" + to_string(a), old_long, 0, a, 0);
    return 0;
}
