// Standalone diagnostic: query-conditional corpus count model on fixed train_calib.
// Reads wiki.train.raw, excludes calib [17500000,17508192) and last holdout=2M bytes.
// Usage: corpus_probe <corpus_path> <out_prefix>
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
    vector<int> qid;               // [NB], -1 if no context
    vector<uint32_t> counts;       // [nk*256]
    vector<int> tot, dist;         // [nk]
    int nk;
};

int main(int argc, char** argv) {
    string corpus_path = argc > 1 ? argv[1] : "/home/ubuntu/data/v3data/wiki.train.raw";
    string out_prefix = argc > 2 ? argv[2] : "/home/ubuntu/data/corpus_probe";
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) { fprintf(stderr, "open fail\n"); return 1; }
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    ifstream fq("/home/ubuntu/data/calib.bin", ios::binary);
    vector<uint8_t> calib(NB);
    if (!fq) {
        ifstream fw(corpus_path, ios::binary);
        fw.seekg(EX_LO);
        fw.read((char*)calib.data(), NB);
    } else {
        fq.read((char*)calib.data(), NB);
    }
    long long limit = clen - HOLDOUT;
    vector<int> orders = {1,2,3,4,5,6,7,8,10,12,14,16,20,24,32,48,64};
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
        // build query contexts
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
    double t_counts = omp_get_wtime();
    fprintf(stderr, "counts built in %.1fs\n", t_counts - t_start);
    // corpus unigram over valid region
    vector<double> unigram(256, 0.5);
    for (long long pos = 0; pos < limit; pos++) {
        if (pos >= EX_LO && pos < EX_HI) continue;
        unigram[corpus[pos]] += 1.0;
    }
    double usum = 0; for (double v : unigram) usum += v;
    for (double &v : unigram) v = log(v / usum);

    struct Scheme {
        string name;
        vector<int> order_indices; // indices into OCs
        int kind; // 0=dirichlet, 1=wittenbell, 2=KN
        double param;
        int prior; // 0=uniform, 1=unigram
    };
    auto idx_of = [&](int L) { for (int i = 0; i < NO; i++) if (orders[i] == L) return i; return -1; };
    vector<Scheme> schemes;
    auto add = [&](string nm, vector<int> ls, int kind, double param, int prior) {
        vector<int> idx; for (int L : ls) { int i = idx_of(L); if (i >= 0) idx.push_back(i); }
        schemes.push_back({nm, idx, kind, param, prior});
    };
    vector<int> base_old = {2,4,6,8,10,12,16};
    for (double a : {0.5, 1.0, 2.0}) add("old_a" + to_string(a), base_old, 0, a, 0);
    vector<int> dense16 = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}; // 9,11,13,15 actually absent! skip
    vector<int> dens = {1,2,3,4,5,6,7,8,10,12,14,16};
    vector<int> dens24 = {1,2,3,4,5,6,7,8,10,12,14,16,20,24};
    vector<int> dens32 = {1,2,3,4,5,6,7,8,10,12,14,16,20,24,32};
    vector<int> dens64 = {1,2,3,4,5,6,7,8,10,12,14,16,20,24,32,48,64};
    vector<int> old16 = {2,4,6,8,10,12,16};
    vector<int> oldadd1 = {1,2,4,6,8,10,12,16};
    for (int prior = 0; prior <= 1; prior++) {
        string ps = prior ? "_uni" : "_unif";
        for (double a : {0.5, 1.0, 2.0, 4.0}) add("dir_a" + to_string(a) + ps + "_old", base_old, 0, a, prior);
        for (double a : {0.5, 1.0, 2.0, 4.0}) add("dir_a" + to_string(a) + ps + "_add1", oldadd1, 0, a, prior);
        for (double a : {0.5, 1.0, 2.0, 4.0}) add("dir_a" + to_string(a) + ps + "_dens",
            prior ? dens24 : dens, 0, a, prior);
        for (double a : {0.5, 1.0, 2.0, 4.0}) add("dir_a" + to_string(a) + ps + "_dens32",
            prior ? dens32 : dens, 0, a, prior);
        add("dir_a1" + ps + "_dens64", dens64, 0, 1.0, prior);
        add("dir_a0.5" + ps + "_dens64", dens64, 0, 0.5, prior);
        for (double c : {0.5, 1.0, 2.0}) add("wb_c" + to_string(c) + ps + "_dens", dens24, 1, c, prior);
        for (double c : {0.5, 1.0, 2.0}) add("wb_c" + to_string(c) + ps + "_dens32", dens32, 1, c, prior);
        for (double D : {0.25, 0.5, 0.75, 1.0}) add("kn_D" + to_string(D) + ps + "_dens", dens24, 2, D, prior);
        for (double D : {0.25, 0.5, 0.75, 1.0}) add("kn_D" + to_string(D) + ps + "_dens64", dens64, 2, D, prior);
    }
    vector<float> p(256);
    vector<float> out_logits(NB * 8);
    for (auto &sc : schemes) {
        double nll = 0.0; long long n = 0;
        for (int b = 0; b < B; b++) {
            for (int i = 1; i < T; i++) {
                if (sc.prior == 0) for (int v = 0; v < 256; v++) p[v] = 1.0f / 256.0f;
                else for (int v = 0; v < 256; v++) p[v] = (float)exp(unigram[v]);
                double sum = 0; for (int v = 0; v < 256; v++) sum += p[v];
                for (int v = 0; v < 256; v++) p[v] = (float)(p[v] / sum);
                for (int oi : sc.order_indices) {
                    const OrderCounts &oc = OCs[oi];
                    int id = oc.qid[(size_t)b * T + i];
                    if (id < 0) continue;
                    int tot = oc.tot[id]; if (tot == 0) continue;
                    int dist = oc.dist[id];
                    const uint32_t* cnt = &oc.counts[(size_t)id * 256];
                    if (sc.kind == 0) {
                        double al = sc.param;
                        double inv = 1.0 / (tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
                    } else if (sc.kind == 1) {
                        double al = sc.param * dist;
                        double inv = 1.0 / (tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)((cnt[v] + al * p[v]) * inv);
                    } else {
                        double D = sc.param;
                        double mass = D * dist / (double)tot;
                        double inv = 1.0 / (double)tot;
                        for (int v = 0; v < 256; v++) {
                            double a = cnt[v] > D ? cnt[v] - D : 0.0;
                            p[v] = (float)(a * inv + mass * p[v]);
                        }
                    }
                }
                int y = calib[(size_t)b * T + i];
                double py = max(1e-12, (double)p[y]);
                nll += -log2d(py);
                n++;
            }
        }
        printf("%-32s bpb %.6f\n", sc.name.c_str(), nll / n);
    }
    // Save selected probability logit bits: dir dense (unigram prior) and KN dense64 for calib
    return 0;
}
