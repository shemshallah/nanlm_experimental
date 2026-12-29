// bitfirst_unified.c — single-file C++20 (ATen/libtorch) engine, CPU + CUDA.
//
// Fresh all-dense bit-first unified byte model: raw bytes -> bits -> bit-first
// core (causal conv + chunked gated linear attention + SwiGLU) -> conditional
// bit head, fresh NoToken/ByTe causal feeders -> symbiotic fusion head, and a
// compact hierarchical concept lexicon memory (concept keys -> member target
// bytes) with active full-definition writes.  No tokenizer and no Python.
//
// Build CPU:
//   g++ -O3 -march=native -std=c++20 -x c++ binarylm/bitfirst_unified.c \
//     -o bitfirst_unified \
//     -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
//     -L$TORCH/lib -Wl,-rpath,$TORCH/lib \
//     -ltorch -ltorch_cpu -lc10 -D_GLIBCXX_USE_CXX11_ABI=1 -pthread
// Build GPU: add -ltorch_cuda -lc10_cuda (requires CUDA-enabled Torch; no CUDA toolkit headers needed).
//
// Modes: selftest | train | eval | inspect

#include <torch/torch.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using torch::Tensor;
using std::string;
using std::vector;

static const char* RAW_MAGIC = "BFCU1\n";
static inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ------------------------------- configuration -------------------------------
struct Cfg {
    int d_model = 64;
    int core_layers = 2;
    int core_heads = 4;
    int head_dim = 16;
    int mlp_hidden = 128;
    int conv_kernel = 3;
    int chunk = 32;

    int feeder_dim = 32;
    int feeder_layers = 1;
    int feeder_kernel = 3;

    int fusion_hid = 64;

    int lex_concepts = 256;
    int lex_members = 8;
    int lex_key_dim = 16;
    int lex_top_concepts = 8;
    int lex_top_members = 4;

    int batch = 1;
    int seq = 64;
    int steps = 4;
    int eval_every = 2;
    float lr = 1.5e-3f;
    float weight_decay = 0.01f;
    float grad_clip = 1.0f;
    float dropout = 0.0f;
    int seed = 1337;
    bool use_lexicon = true;

    vector<int64_t> to_i64() const {
        return {
            d_model, core_layers, core_heads, head_dim, mlp_hidden,
            conv_kernel, chunk, feeder_dim, feeder_layers, feeder_kernel,
            fusion_hid, lex_concepts, lex_members, lex_key_dim,
            lex_top_concepts, lex_top_members, batch, seq, steps, eval_every,
            seed, use_lexicon ? 1 : 0
        };
    }
    void from_i64(const Tensor& t) {
        auto v = t.to(torch::kCPU, torch::kLong).contiguous();
        const int64_t* a = v.data_ptr<int64_t>();
        d_model = a[0]; core_layers = a[1]; core_heads = a[2]; head_dim = a[3];
        mlp_hidden = a[4]; conv_kernel = a[5]; chunk = a[6];
        feeder_dim = a[7]; feeder_layers = a[8]; feeder_kernel = a[9];
        fusion_hid = a[10]; lex_concepts = a[11]; lex_members = a[12];
        lex_key_dim = a[13]; lex_top_concepts = a[14]; lex_top_members = a[15];
        batch = a[16]; seq = a[17]; steps = a[18]; eval_every = a[19];
        seed = a[20]; use_lexicon = a[21] != 0;
    }
};

// ------------------------------ raw tensors ----------------------------------
static void read_raw_file(const string& path, std::map<string, Tensor>& out,
                          Cfg& cfg, torch::Device dev) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "cannot open raw " << path << "\n"; exit(2); }
    char magic[6]; f.read(magic, 6);
    if (memcmp(magic, RAW_MAGIC, 6) != 0) {
        std::cerr << "bad bitfirst raw magic\n"; exit(2);
    }
    uint32_t n = 0; f.read((char*)&n, 4);
    for (uint32_t i = 0; i < n; ++i) {
        uint16_t nl; f.read((char*)&nl, 2);
        string name(nl, '\0'); f.read(&name[0], nl);
        uint8_t dt, nd; f.read((char*)&dt, 1); f.read((char*)&nd, 1);
        vector<int64_t> shape(nd);
        for (int j = 0; j < nd; ++j) f.read((char*)&shape[j], 8);
        int64_t numel = 1; for (auto d : shape) numel *= d;
        if (dt == 0) {
            vector<char> buf((size_t)numel * 4); f.read(buf.data(), buf.size());
            auto t = torch::from_blob(buf.data(), shape,
                                      torch::TensorOptions().dtype(torch::kFloat32)).clone();
            if (name == "__cfg") { cfg.from_i64(t); }
            out[name] = t.to(dev);
        } else if (dt == 1) {
            vector<char> buf((size_t)numel * 8); f.read(buf.data(), buf.size());
            auto t = torch::from_blob(buf.data(), shape,
                                      torch::TensorOptions().dtype(torch::kInt64)).clone();
            if (name == "__cfg") { cfg.from_i64(t); }
            out[name] = t.to(dev);
        }
    }
}

static void write_raw_file(const string& path, const std::map<string, Tensor>& P) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::cerr << "cannot write raw " << path << "\n"; exit(2); }
    f.write(RAW_MAGIC, 6);
    uint32_t n = (uint32_t)P.size(); f.write((char*)&n, 4);
    for (auto& kv : P) {
        Tensor t = kv.second.detach().to(torch::kCPU).contiguous();
        const string& name = kv.first;
        uint16_t nl = (uint16_t)name.size(); f.write((char*)&nl, 2);
        f.write(name.data(), nl);
        uint8_t dt = (t.scalar_type() == torch::kInt64) ? 1 : 0;
        auto tf = (dt == 1) ? t : t.to(torch::kFloat32);
        uint8_t nd = (uint8_t)tf.dim(); f.write((char*)&dt, 1); f.write((char*)&nd, 1);
        for (int j = 0; j < tf.dim(); ++j) {
            int64_t d = tf.size(j); f.write((char*)&d, 8);
        }
        size_t nb = (size_t)tf.numel() * (dt == 1 ? 8 : 4);
        f.write((const char*)tf.data_ptr(), nb);
    }
}

// ------------------------------- helpers -------------------------------------
static inline Tensor lin(const Tensor& x, const Tensor& w, const Tensor& b) {
    return x.matmul(w.t()) + b;
}
static inline Tensor l2norm(const Tensor& x, int dim, float eps = 1e-6f) {
    auto n = x.norm(2, dim, true).clamp_min(eps);
    return x / n;
}
static inline Tensor rmsnorm(const Tensor& x, const Tensor& w, const Tensor& b,
                             float eps = 1e-5f) {
    auto n = torch::rsqrt(x.pow(2).mean(-1, true) + eps);
    return x * n * w + b;
}
static inline Tensor logsumexp_last(const Tensor& x) {
    auto mx = x.max(-1, true);
    auto m = std::get<0>(mx);
    return (x - m).exp().sum(-1).log() + m.squeeze(-1);
}
static inline Tensor conditional_bits(const Tensor& bits) {
    // bits [B,T,8] float -> boolean/long target conditions used by bit head.
    return bits;
}

// Ensure positions beyond T stay causal-neutral: each helper uses slices only
// from <= t.  Chunked gated linear attention avoids T^2 full-sequence memory.
static Tensor causal_dwconv(const Tensor& x, const Tensor& w, const Tensor& b,
                            int kernel, int dilation = 1) {
    // x [B,T,D], w [D,K], b [D]
    int B = x.size(0), T = x.size(1), D = x.size(2);
    Tensor out = b.reshape({1, 1, D}).expand({B, T, D}).clone();
    for (int j = 0; j < kernel; ++j) {
        int sh = j * dilation;
        Tensor shifted;
        if (sh == 0) {
            shifted = x;
        } else if (sh >= T) {
            continue;
        } else {
            auto z = torch::zeros({B, sh, D}, x.options());
            shifted = torch::cat({z, x.slice(1, 0, T - sh)}, 1);
        }
        out = out + shifted * w.select(1, j).reshape({1, 1, D});
    }
    return out;
}

static Tensor gla_forward(const Tensor& x, const Tensor& qw, const Tensor& qb,
                          const Tensor& kw, const Tensor& kb,
                          const Tensor& vw, const Tensor& vb,
                          const Tensor& gw, const Tensor& gb,
                          const Tensor& ow, const Tensor& ob,
                          const Cfg& cfg) {
    int B = x.size(0), T = x.size(1), D = x.size(2);
    int H = cfg.core_heads, Dh = cfg.head_dim;
    auto q = lin(x, qw, qb).reshape({B, T, H, Dh}).transpose(1, 2);
    auto k = lin(x, kw, kb).reshape({B, T, H, Dh}).transpose(1, 2);
    auto v = lin(x, vw, vb).reshape({B, T, H, Dh}).transpose(1, 2);
    auto g = torch::sigmoid(lin(x, gw, gb).transpose(1, 2)); // [B,H,T]
    q = l2norm(q, -1);
    k = l2norm(k, -1);
    auto logg = (g + 1e-6f).log();
    Tensor state = torch::zeros({B, H, Dh, Dh}, x.options());
    vector<Tensor> outs;
    int C = std::max(1, cfg.chunk);
    for (int s = 0; s < T; s += C) {
        int e = std::min(T, s + C);
        int L = e - s;
        auto qc = q.slice(2, s, e); // [B,H,L,Dh]
        auto kc = k.slice(2, s, e);
        auto vc = v.slice(2, s, e);
        auto logc = logg.slice(2, s, e);
        auto cum = logc.cumsum(-1); // [B,H,L]
        auto scores = torch::matmul(qc, kc.transpose(-1, -2)); // [B,H,L,L]
        auto diff = cum.unsqueeze(-1) - cum.unsqueeze(-2);
        auto ar = torch::arange(L, x.options().dtype(torch::kLong));
        auto mask = (ar.unsqueeze(1) >= ar.unsqueeze(0)).reshape({1, 1, L, L});
        auto decay = torch::exp(diff.clamp_max(20.0f)) * mask.to(x.dtype());
        auto intra = torch::matmul(scores * decay, vc);
        auto exp_cum = torch::exp(cum).unsqueeze(-1); // [B,H,L,1]
        auto inter = torch::matmul(qc * exp_cum, state);
        auto out_chunk = intra + inter;
        outs.push_back(out_chunk);
        auto last = cum.select(2, L - 1).reshape({B, H, 1, 1});
        auto end_decay = torch::exp(last);
        auto kdecay = kc * torch::exp(last - cum.unsqueeze(-1));
        state = state * end_decay + torch::matmul(kdecay.transpose(-1, -2), vc);
    }
    auto y = torch::cat(outs, 2).transpose(1, 2).contiguous().reshape({B, T, H * Dh});
    return lin(y, ow, ob);
}

static Tensor feed_forward(const Tensor& bits, const string& prefix,
                           const std::map<string, Tensor>& W, const Cfg& cfg) {
    int B = bits.size(0), T = bits.size(1);
    int fd = cfg.feeder_dim;
    auto x = lin(bits, W.at(prefix + ".in_w"), W.at(prefix + ".in_b"));
    for (int l = 0; l < cfg.feeder_layers; ++l) {
        string p = prefix + ".l" + std::to_string(l);
        auto h = rmsnorm(x, W.at(p + ".norm_w"), W.at(p + ".norm_b"));
        int dil = (l % 2 == 0) ? 1 : 2;
        auto c = causal_dwconv(h, W.at(p + ".conv_w"), W.at(p + ".conv_b"),
                               cfg.feeder_kernel, dil);
        c = torch::silu(c);
        c = lin(c, W.at(p + ".lin_w"), W.at(p + ".lin_b"));
        auto alpha = torch::sigmoid(W.at(p + ".alpha"));
        x = x + alpha * c;
    }
    return x;
}

static Tensor bit_head_forward(const Tensor& h, const Tensor& target_bits,
                               const std::map<string, Tensor>& W) {
    // Conditional bit logits: bit b uses bits < b of the target byte only.
    int B = h.size(0), T = h.size(1);
    auto base = lin(h, W.at("head_w"), W.at("head_b")); // [B,T,8]
    auto pw = W.at("head_prefix_w"); // [8,8]
    Tensor prefix = torch::zeros({B, T}, h.options().dtype(torch::kLong));
    vector<Tensor> logs;
    for (int b = 0; b < 8; ++b) {
        auto lb = base.select(2, b);
        if (b > 0) {
            auto tb = (target_bits.slice(2, 0, b) > 0.5).to(h.dtype()); // [B,T,b]
            auto w = pw.select(0, b).slice(0, 0, b).reshape({1, 1, b});
            lb = lb + (tb * w).sum(-1);
        }
        logs.push_back(lb);
    }
    return torch::stack(logs, -1);
}

static Tensor byte_logits_to_bit_logits(const Tensor& bl, const Tensor& target_bits) {
    // bl [B,T,256] -> conditional bit logits [B,T,8] given target prefix bits.
    int B = bl.size(0), T = bl.size(1);
    auto lp = torch::log_softmax(bl, -1);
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
            prefix = prefix * 2 + (target_bits.select(2, b) > 0.5).to(torch::kLong);
        }
    }
    return torch::stack(outs, -1);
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

struct BitFirstModel {
    Cfg cfg;
    torch::Device dev;
    std::map<string, Tensor> W;

    BitFirstModel(const Cfg& c, torch::Device d) : cfg(c), dev(d) {
        init();
    }

    Tensor param(const string& n, vector<int64_t> shape, float scale = 0.02f,
                 bool trainable = true) {
        auto t = torch::randn(shape, torch::TensorOptions().dtype(torch::kFloat32)) * scale;
        t = t.to(dev);
        if (is_trainable(n) && trainable) t.set_requires_grad(true);
        W[n] = t;
        return W[n];
    }
    Tensor zero(const string& n, vector<int64_t> shape) {
        auto t = torch::zeros(shape, torch::TensorOptions().dtype(torch::kFloat32)).to(dev);
        if (is_trainable(n)) t.set_requires_grad(true);
        W[n] = t;
        return W[n];
    }
    Tensor ones(const string& n, vector<int64_t> shape) {
        auto t = torch::ones(shape, torch::TensorOptions().dtype(torch::kFloat32)).to(dev);
        if (is_trainable(n)) t.set_requires_grad(true);
        W[n] = t;
        return W[n];
    }

    void init() {
        torch::NoGradGuard no_grad;
        torch::manual_seed(cfg.seed);
        int D = cfg.d_model, H = cfg.core_heads, Dh = cfg.head_dim;
        int MLP = cfg.mlp_hidden, FD = cfg.feeder_dim;
        float sc = 1.0f / std::sqrt((float)D);
        // bit encoder
        param("bitenc_w", {D, 8}, 0.1f);
        zero("bitenc_b", {D});
        // core blocks
        for (int l = 0; l < cfg.core_layers; ++l) {
            string p = "core.l" + std::to_string(l);
            ones(p + ".norm1_w", {D}); zero(p + ".norm1_b", {D});
            param(p + ".conv_w", {D, (int64_t)cfg.conv_kernel}, 0.05f);
            zero(p + ".conv_b", {D});
            param(p + ".q_w", {H * Dh, D}, sc); zero(p + ".q_b", {H * Dh});
            param(p + ".k_w", {H * Dh, D}, sc); zero(p + ".k_b", {H * Dh});
            param(p + ".v_w", {H * Dh, D}, sc); zero(p + ".v_b", {H * Dh});
            param(p + ".g_w", {H, D}, sc); zero(p + ".g_b", {H});
            param(p + ".o_w", {D, H * Dh}, sc); zero(p + ".o_b", {D});
            ones(p + ".norm2_w", {D}); zero(p + ".norm2_b", {D});
            param(p + ".mlp13_w", {2 * MLP, D}, sc); zero(p + ".mlp13_b", {2 * MLP});
            param(p + ".mlp2_w", {D, MLP}, sc); zero(p + ".mlp2_b", {D});
            zero("core_gate_conv_" + std::to_string(l), {1});
            zero("core_gate_gla_" + std::to_string(l), {1});
            zero("core_gate_mlp_" + std::to_string(l), {1});
            W.at("core_gate_conv_" + std::to_string(l)).fill_(0.1f);
            W.at("core_gate_gla_" + std::to_string(l)).fill_(0.1f);
            W.at("core_gate_mlp_" + std::to_string(l)).fill_(0.1f);
        }
        // conditional head
        param("head_w", {8, D}, sc); zero("head_b", {8});
        param("head_prefix_w", {8, 8}, 0.05f);
        // fresh feeders
        for (const string& pref : {string("nt"), string("bt")}) {
            param(pref + ".in_w", {FD, 8}, 0.1f); zero(pref + ".in_b", {FD});
            for (int l = 0; l < cfg.feeder_layers; ++l) {
                string p = pref + ".l" + std::to_string(l);
                ones(p + ".norm_w", {FD}); zero(p + ".norm_b", {FD});
                param(p + ".conv_w", {FD, (int64_t)cfg.feeder_kernel}, 0.05f);
                zero(p + ".conv_b", {FD});
                param(p + ".lin_w", {FD, FD}, 1.0f / std::sqrt((float)FD));
                zero(p + ".lin_b", {FD});
                zero(p + ".alpha", {1}); W.at(p + ".alpha").fill_(0.1f);
            }
        }
        // fusion
        int fin = D + 2 * FD;
        param("fusion_w1", {cfg.fusion_hid, fin}, 1.0f / std::sqrt((float)fin));
        zero("fusion_b1", {cfg.fusion_hid});
        param("fusion_w2", {8, cfg.fusion_hid}, 1.0f / std::sqrt((float)cfg.fusion_hid));
        zero("fusion_b2", {8});
        // compact hierarchical concept lexicon
        if (cfg.use_lexicon) {
            int C = cfg.lex_concepts, P = cfg.lex_members, K = cfg.lex_key_dim;
            param("lex_query_w", {K, D}, 1.0f / std::sqrt((float)D));
            zero("lex_query_b", {K});
            zero("lex_concept_keys", {C, K});
            zero("lex_member_keys", {C, P, K});
            W.at("lex_member_keys").set_requires_grad(false);
            zero("lex_concept_used", {C});
            W.at("lex_concept_used").fill_(-0.0f);
            auto mt = torch::full({C, P}, -1.0f,
                                  torch::TensorOptions().dtype(torch::kFloat32)).to(dev);
            W["lex_member_targets"] = mt;
            zero("lex_member_valid", {C, P});
            zero("lex_read_gate", {8});
            zero("lex_log_temp", {1}); W.at("lex_log_temp").fill_((float)std::log(8.0));
            zero("lex_member_temp", {1}); W.at("lex_member_temp").fill_((float)std::log(8.0));
            zero("lex_trust_w", {D}); zero("lex_trust_b", {1});
            zero("lex_sim_scale", {1}); zero("lex_sim_bias", {1});
            zero("lex_unknown_w", {D}); zero("lex_unknown_b", {1});
        }
    }

    Tensor lex_read(const Tensor& h, const Tensor& target_bits) {
        int B = h.size(0), T = h.size(1), D = h.size(2);
        if (!cfg.use_lexicon) return torch::zeros({B, T, 8}, h.options());
        int C = cfg.lex_concepts, P = cfg.lex_members, K = cfg.lex_key_dim;
        auto used = (W.at("lex_concept_used") > 0);
        int n_used = (int)used.sum().item<int64_t>();
        if (n_used <= 0) return torch::zeros({B, T, 8}, h.options());
        auto q = lin(h, W.at("lex_query_w"), W.at("lex_query_b"));
        q = l2norm(q, -1);
        auto ck = l2norm(W.at("lex_concept_keys"), -1);
        float temp = std::exp(std::clamp(W.at("lex_log_temp").item<float>(), -2.0f, 5.0f));
        float mtemp = std::exp(std::clamp(W.at("lex_member_temp").item<float>(), -2.0f, 5.0f));
        auto scores = torch::matmul(q, ck.t()) * temp; // [B,T,C]
        auto neg = torch::full_like(scores, -1e9f);
        auto valid = used.reshape({1, 1, C});
        scores = torch::where(valid, scores, neg);
        int kc = std::min(cfg.lex_top_concepts, n_used);
        auto top = scores.topk(kc, -1);
        auto top_scores = std::get<0>(top);
        auto top_idx = std::get<1>(top);
        auto lse = logsumexp_last(scores);
        auto top_post = torch::exp(top_scores - lse.unsqueeze(-1));
        auto punk = torch::exp(-lse);
        auto wsum = top_post.sum(-1, true).clamp_min(1e-9);
        auto w = top_post / wsum;
        // Flatten candidate member tables for selected concepts.
        auto mk_flat = l2norm(W.at("lex_member_keys"), -1).reshape({C * P, K});
        auto mt_flat = W.at("lex_member_targets").reshape({C * P});
        auto mv_flat = W.at("lex_member_valid").reshape({C * P});
        auto ar = torch::arange(P, h.options().dtype(torch::kLong));
        auto idx = (top_idx.unsqueeze(-1) * P + ar).reshape({B, T, kc * P});
        auto flat_idx = idx.reshape({-1});
        auto msel = mk_flat.index_select(0, flat_idx).reshape({B, T, kc * P, K});
        auto tsel = mt_flat.index_select(0, flat_idx).reshape({B, T, kc * P});
        auto vsel = mv_flat.index_select(0, flat_idx).reshape({B, T, kc * P});
        auto mscores = (msel * q.unsqueeze(2)).sum(-1) * mtemp;
        mscores = torch::where(vsel > 0, mscores, torch::full_like(mscores, -1e9f));
        int km = std::min(cfg.lex_top_members, kc * P);
        auto mt = mscores.topk(km, -1);
        auto mw = torch::softmax(std::get<0>(mt), -1);
        auto midx = std::get<1>(mt);
        auto targets = tsel.gather(2, midx); // [B,T,km]
        auto mvalid = vsel.gather(2, midx);
        auto owner = w.unsqueeze(-1).expand({B, T, kc, P}).reshape({B, T, kc * P});
        auto owner_sel = owner.gather(2, midx);
        auto wm = mw * owner_sel * (mvalid > 0).to(h.dtype());
        wm = wm / wm.sum(-1, true).clamp_min(1e-9);
        auto bl = torch::zeros({B, T, 256}, h.options());
        auto tidx = targets.clamp(0, 255).to(torch::kLong);
        bl.scatter_add_(2, tidx, wm * 4.0f);
        auto bit = byte_logits_to_bit_logits(bl, target_bits);
        auto conf = top_post.select(2, 0);
        auto trust_logit = lin(h, W.at("lex_trust_w").reshape({1, D}),
                               W.at("lex_trust_b")).squeeze(-1) +
                           conf * W.at("lex_sim_scale").item<float>() +
                           W.at("lex_sim_bias").item<float>();
        auto trust = torch::sigmoid(trust_logit).unsqueeze(-1);
        auto gate = W.at("lex_read_gate").reshape({1, 1, 8});
        return bit * (1.0f - punk.unsqueeze(-1)) * (gate * trust);
    }

    // Store every byte prediction position of a definition into free concept
    // chunks.  h_core [T,D], target_bytes [T] long tensor on device.
    int lex_write_full_definition(const Tensor& h_core, const Tensor& target_bytes) {
        if (!cfg.use_lexicon) return 0;
        auto hh = h_core.reshape({-1, cfg.d_model});
        auto tb = target_bytes.reshape({-1});
        int T = hh.size(0);
        int P = cfg.lex_members, K = cfg.lex_key_dim, C = cfg.lex_concepts;
        auto q = l2norm(lin(hh, W.at("lex_query_w"), W.at("lex_query_b")), -1);
        int n_chunks = (T + P - 1) / P;
        auto used = W.at("lex_concept_used");
        vector<int> free;
        for (int c = 0; c < C && (int)free.size() < n_chunks; ++c) {
            if (used[c].item<float>() <= 0.0f) free.push_back(c);
        }
        int written_chunks = (int)free.size();
        torch::NoGradGuard no_grad;
        for (int j = 0; j < written_chunks; ++j) {
            int cid = free[j];
            int lo = j * P, hi = std::min(T, lo + P), n = hi - lo;
            auto keys = q.slice(0, lo, hi).clone(); // [n,K]
            W.at("lex_member_keys")[cid].zero_();
            W.at("lex_member_keys")[cid].slice(0, 0, n).copy_(keys);
            W.at("lex_member_targets")[cid].fill_(-1.0f);
            W.at("lex_member_targets")[cid].slice(0, 0, n).copy_(tb.slice(0, lo, hi).to(torch::kFloat32));
            W.at("lex_member_valid")[cid].zero_();
            W.at("lex_member_valid")[cid].slice(0, 0, n).fill_(1.0f);
            auto ck = keys.mean(0);
            ck = l2norm(ck.unsqueeze(0), -1).squeeze(0);
            W.at("lex_concept_keys")[cid].copy_(ck);
            W.at("lex_concept_used")[cid].fill_(1.0f);
        }
        return written_chunks;
    }

    Tensor forward(const Tensor& input_bits, const Tensor& target_bits,
                   Tensor* core_logits_out = nullptr) {
        int B = input_bits.size(0), T = input_bits.size(1), D = cfg.d_model;
        auto x = lin(input_bits, W.at("bitenc_w"), W.at("bitenc_b"));
        for (int l = 0; l < cfg.core_layers; ++l) {
            string p = "core.l" + std::to_string(l);
            auto h = rmsnorm(x, W.at(p + ".norm1_w"), W.at(p + ".norm1_b"));
            auto conv = causal_dwconv(h, W.at(p + ".conv_w"), W.at(p + ".conv_b"),
                                      cfg.conv_kernel, 1);
            conv = torch::silu(conv);
            auto gc = torch::sigmoid(W.at("core_gate_conv_" + std::to_string(l)));
            x = x + gc * conv;
            auto h2 = rmsnorm(x, W.at(p + ".norm1_w"), W.at(p + ".norm1_b"));
            auto gla = gla_forward(h2, W.at(p + ".q_w"), W.at(p + ".q_b"),
                                   W.at(p + ".k_w"), W.at(p + ".k_b"),
                                   W.at(p + ".v_w"), W.at(p + ".v_b"),
                                   W.at(p + ".g_w"), W.at(p + ".g_b"),
                                   W.at(p + ".o_w"), W.at(p + ".o_b"), cfg);
            auto gg = torch::sigmoid(W.at("core_gate_gla_" + std::to_string(l)));
            x = x + gg * gla;
            auto h3 = rmsnorm(x, W.at(p + ".norm2_w"), W.at(p + ".norm2_b"));
            auto mlp = lin(h3, W.at(p + ".mlp13_w"), W.at(p + ".mlp13_b"));
            auto parts = mlp.chunk(2, -1);
            auto act = torch::silu(parts[0]) * parts[1];
            auto out = lin(act, W.at(p + ".mlp2_w"), W.at(p + ".mlp2_b"));
            auto gm = torch::sigmoid(W.at("core_gate_mlp_" + std::to_string(l)));
            x = x + gm * out;
        }
        auto core_logits = bit_head_forward(x, target_bits, W);
        auto nt = feed_forward(input_bits, "nt", W, cfg);
        auto bt = feed_forward(input_bits, "bt", W, cfg);
        auto fused_in = torch::cat({x, nt, bt}, -1);
        auto fh = torch::silu(lin(fused_in, W.at("fusion_w1"), W.at("fusion_b1")));
        auto fusion_logits = lin(fh, W.at("fusion_w2"), W.at("fusion_b2"));
        auto logits = core_logits + fusion_logits;
        if (cfg.use_lexicon) logits = logits + lex_read(x, target_bits);
        if (core_logits_out) *core_logits_out = core_logits;
        return logits;
    }
};

// ------------------------------- AdamW ---------------------------------------
struct AdamW {
    std::map<string, Tensor> m, v;
    float lr, wd, eps = 1e-8f;
    int step = 0;
    AdamW(float lr_, float wd_) : lr(lr_), wd(wd_) {}
    void update(std::map<string, Tensor>& W, float clip) {
        ++step;
        torch::NoGradGuard ng;
        double norm2 = 0.0;
        for (auto& kv : W) {
            auto& t = kv.second;
            if (!t.requires_grad() || !t.grad().defined()) continue;
            auto g = t.grad();
            norm2 += g.pow(2).sum().item<double>();
        }
        float scale = 1.0f;
        double norm = std::sqrt(norm2);
        if (clip > 0 && norm > clip) scale = clip / (float)norm;
        float b1 = 0.9f, b2 = 0.999f;
        for (auto& kv : W) {
            const string& n = kv.first;
            auto& t = kv.second;
            if (!t.requires_grad() || !t.grad().defined()) continue;
            auto g = t.grad() * scale;
            if (!m.count(n)) {
                m[n] = torch::zeros_like(t);
                v[n] = torch::zeros_like(t);
            }
            auto& mt = m[n];
            auto& vt = v[n];
            mt.mul_(b1).add_(g, 1.0f - b1);
            vt.mul_(b2).addcmul_(g, g, 1.0f - b2);
            float bc1 = 1.0f - std::pow(b1, (float)step);
            float bc2 = 1.0f - std::pow(b2, (float)step);
            auto mhat = mt / bc1;
            auto vhat = vt / bc2;
            t.data().addcdiv_(mhat, vhat.sqrt() + eps, -lr);
            if (wd > 0) t.data().mul_(1.0f - lr * wd);
        }
    }
    void zero_grad(std::map<string, Tensor>& W) {
        for (auto& kv : W) {
            if (kv.second.requires_grad()) { auto g = kv.second.grad(); if (g.defined()) g.zero_(); }
        }
    }
};

// ------------------------------ byte helpers ---------------------------------
static Tensor bytes_to_bits(const Tensor& bytes) {
    // bytes [B,T] uint8/int64 -> [B,T,8] MSB-first float32 bits.
    auto b = bytes.to(torch::kLong).unsqueeze(-1);
    vector<Tensor> bits;
    for (int sh = 7; sh >= 0; --sh) {
        auto shifted = torch::floor(b.to(torch::kFloat64) / (double)(1LL << sh)).to(torch::kLong);
        bits.push_back(torch::remainder(shifted, 2).to(torch::kFloat32));
    }
    return torch::cat(bits, -1);
}

struct ByteCorpus {
    vector<uint8_t> data;
    size_t length = 0;
    int64_t excl_lo = 0, excl_hi = 0, holdout = 0;
    bool load(const string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        length = (size_t)f.tellg(); f.seekg(0);
        data.resize(length); f.read((char*)data.data(), length);
        return true;
    }
    int64_t max_start() const {
        int64_t lim = (int64_t)length - holdout;
        return std::max<int64_t>(0, lim - 2);
    }
    bool span_ok(int64_t s, int len) const {
        if (s < 0 || s + len > max_start() + 1) return false;
        if (excl_hi > excl_lo && !(s + len <= excl_lo || s >= excl_hi)) return false;
        return true;
    }
};

static std::pair<Tensor, Tensor> sample_batch(const ByteCorpus& corpus, int B,
                                              int T, torch::Device dev,
                                              std::mt19937& rng) {
    int64_t maxs = corpus.max_start();
    vector<int64_t> raw((size_t)B * (T + 1));
    for (int b = 0; b < B; ++b) {
        int64_t s = 0;
        for (int tries = 0; tries < 1000; ++tries) {
            s = (int64_t)(rng() % (uint64_t)std::max<int64_t>(1, maxs + 1));
            if (corpus.span_ok(s, T + 1)) break;
        }
        for (int i = 0; i <= T; ++i) raw[(size_t)b * (T + 1) + i] = corpus.data[s + i];
    }
    auto bytes = torch::from_blob(raw.data(), {B, T + 1},
                                  torch::TensorOptions().dtype(torch::kInt64)).clone().to(dev);
    auto bits = bytes_to_bits(bytes);
    auto inp = bits.slice(1, 0, T).contiguous();
    auto tgt = bits.slice(1, 1, T + 1).contiguous();
    return {inp, tgt};
}

static double bce_bpb(const Tensor& logits, const Tensor& tgt) {
    auto bce_mean = torch::binary_cross_entropy_with_logits(logits, tgt);
    double total = bce_mean.item<double>() * (double)logits.numel() / std::log(2.0);
    double positions = (double)(logits.size(0) * logits.size(1));
    return total / std::max(1.0, positions);
}

static double evaluate_bytes(BitFirstModel& model, const vector<uint8_t>& data,
                             int64_t offset, int length, torch::Device dev) {
    int T = (int)std::min<int64_t>(length - 1, model.cfg.seq);
    if (T <= 0) return 0.0;
    vector<int64_t> raw(T + 1);
    for (int i = 0; i <= T; ++i) raw[i] = data[(size_t)offset + i];
    auto bytes = torch::from_blob(raw.data(), {1, T + 1},
                                  torch::TensorOptions().dtype(torch::kInt64)).clone().to(dev);
    auto bits = bytes_to_bits(bytes);
    auto inp = bits.slice(1, 0, T).contiguous();
    auto tgt = bits.slice(1, 1, T + 1).contiguous();
    auto logits = model.forward(inp, tgt);
    return bce_bpb(logits, tgt);
}

// -------------------------------- selftest -----------------------------------
static int selftest(torch::Device dev, bool use_cuda_build) {
    std::cout << "BITFIRST_SELFTEST device=" << dev << " cuda_build="
              << (use_cuda_build ? "1" : "0") << "\n";
    Cfg cfg; // small architecture for fast deterministic selftest
    cfg.d_model = 32; cfg.core_layers = 2; cfg.core_heads = 2; cfg.head_dim = 8;
    cfg.mlp_hidden = 64; cfg.chunk = 8; cfg.feeder_dim = 16; cfg.feeder_layers = 1;
    cfg.fusion_hid = 32; cfg.lex_concepts = 8; cfg.lex_members = 4;
    cfg.lex_key_dim = 8; cfg.lex_top_concepts = 4; cfg.lex_top_members = 2;
    cfg.batch = 2; cfg.seq = 12; cfg.steps = 3; cfg.eval_every = 1; cfg.lr = 3e-3f;
    BitFirstModel model(cfg, dev);

    // 1) raw bytes -> MSB-first bits
    vector<int64_t> arr = {0, 1, 127, 128, 255};
    auto bytes = torch::from_blob(arr.data(), {1, 5},
                                  torch::TensorOptions().dtype(torch::kInt64)).clone().to(dev);
    auto bits = bytes_to_bits(bytes);
    if (bits.size(0) != 1 || bits.size(1) != 5 || bits.size(2) != 8) {
        std::cerr << "bits shape failed\n"; return 1;
    }
    auto bcpu = bits.to(torch::kCPU);
    if (bcpu[0][1][7].item<float>() != 1.0f ||
        bcpu[0][3][0].item<float>() != 1.0f ||
        bcpu[0][4][0].item<float>() != 1.0f) {
        std::cerr << "bit order failed\n"; return 1;
    }
    std::cout << "SELFTEST_BITS_OK\n";

    // 2) causal forward + conditional bit prefix causality
    auto inp = bits.slice(1, 0, 4).contiguous();
    auto tgt = bits.slice(1, 1, 5).contiguous();
    auto input2 = inp.clone();
    input2.select(1, 3).fill_(0.0f); // alter last input byte only
    auto l1 = model.forward(inp, tgt);
    auto l2 = model.forward(input2, tgt);
    auto diff_prefix = (l1.slice(1, 0, 3) - l2.slice(1, 0, 3)).abs().max().item<float>();
    auto diff_last = (l1.slice(1, 3, 4) - l2.slice(1, 3, 4)).abs().max().item<float>();
    if (diff_prefix != 0.0f) {
        std::cerr << "strict causality failed diff=" << diff_prefix << "\n"; return 1;
    }
    auto tgt3 = tgt.clone();
    float cur_bit = tgt3.index({0, 2, 4}).item<float>();
    tgt3.index_put_({0, 2, 4}, torch::tensor(1.0f - cur_bit,
                      torch::TensorOptions().dtype(torch::kFloat32).device(dev)));
    auto l3 = model.forward(inp, tgt3);
    auto bit_prefix_zero = (l1.select(1, 2).slice(1, 0, 4) -
                            l3.select(1, 2).slice(1, 0, 4)).abs().max().item<float>();
    auto bit_after_nonzero = (l1.select(1, 2).slice(1, 4, 8) -
                              l3.select(1, 2).slice(1, 4, 8)).abs().max().item<float>();
    if (bit_prefix_zero != 0.0f || bit_after_nonzero <= 0.0f) {
        std::cerr << "conditional bit prefix test failed prefix=" << bit_prefix_zero
                  << " after=" << bit_after_nonzero << "\n"; return 1;
    }
    std::cout << "SELFTEST_CAUSAL_OK last_delta=" << diff_last
              << " bit_delta=" << bit_after_nonzero << "\n";

    // 3) concept lexicon active write + hierarchical read (nonzero gate)
    auto hcore = torch::randn({1, 16, cfg.d_model}, model.W.at("bitenc_w").options());
    vector<int64_t> tgt_bytes(16);
    for (int i = 0; i < 16; ++i) tgt_bytes[i] = (i * 17 + 3) % 256;
    auto ty = torch::from_blob(tgt_bytes.data(), {16},
                               torch::TensorOptions().dtype(torch::kInt64)).clone().to(dev);
    int chunks = model.lex_write_full_definition(hcore, ty);
    if (chunks <= 0 || model.W.at("lex_concept_used").sum().item<float>() <= 0.0f) {
        std::cerr << "lexicon write failed\n"; return 1;
    }
    model.W.at("lex_read_gate").data().fill_(0.05f);
    auto ltgt = torch::randint(0, 2, {1, 16, 8},
                               hcore.options().dtype(torch::kFloat32));
    auto lex_res = model.lex_read(hcore, ltgt);
    if (!torch::isfinite(lex_res).all().item<bool>()) {
        std::cerr << "lexicon read nonfinite\n"; return 1;
    }
    std::cout << "SELFTEST_LEXICON_OK chunks=" << chunks
              << " concepts=" << model.W.at("lex_concept_used").sum().item<float>()
              << " used=" << torch::isfinite(lex_res).all().item<bool>() << "\n";

    // 4) backward + AdamW step on a raw byte batch
    ByteCorpus corpus;
    vector<uint8_t> synth(1024);
    for (int i = 0; i < 1024; ++i) synth[i] = (uint8_t)((i * 37 + 11) % 251);
    corpus.data = synth; corpus.length = synth.size();
    std::mt19937 rng(7);
    AdamW opt(cfg.lr, cfg.weight_decay);
    auto [bi, btgt] = sample_batch(corpus, cfg.batch, cfg.seq, dev, rng);
    auto before = model.W.at("bitenc_w").detach().clone();
    auto logits = model.forward(bi, btgt);
    auto loss = torch::binary_cross_entropy_with_logits(logits, btgt);
    if (!torch::isfinite(loss).all().item<bool>()) {
        std::cerr << "loss nonfinite\n"; return 1;
    }
    opt.zero_grad(model.W);
    loss.backward();
    opt.update(model.W, cfg.grad_clip);
    auto delta = (model.W.at("bitenc_w").detach() - before).abs().max().item<float>();
    if (delta <= 0.0f) { std::cerr << "no parameter update\n"; return 1; }
    std::cout << "SELFTEST_TRAIN_OK loss=" << loss.item<float>()
              << " delta=" << delta << "\n";

    // 5) raw checkpoint roundtrip
    const char* tmpdir = std::getenv("TMPDIR");
    string tmp_path = string(tmpdir && *tmpdir ? tmpdir : ".") +
                      "/bitfirst_unified_selftest.raw";
    auto snapshot = model.W;
    snapshot["__cfg"] = torch::tensor(cfg.to_i64(),
                                      torch::TensorOptions().dtype(torch::kInt64));
    write_raw_file(tmp_path, snapshot);
    Cfg cfg2;
    std::map<string, Tensor> loaded;
    read_raw_file(tmp_path, loaded, cfg2, dev);
    BitFirstModel model2(cfg2, dev);
    for (auto& kv : model2.W) {
        if (loaded.count(kv.first)) {
            bool req = kv.second.requires_grad();
            kv.second = loaded[kv.first].detach().clone().requires_grad_(req);
        }
    }
    for (auto& kv : model2.W) {
        if (kv.second.requires_grad()) kv.second.set_requires_grad(true);
    }
    model2.forward(bi, btgt); // ensure graph loads
    // Compare eval output numerically with model (disable grad).
    torch::NoGradGuard ng;
    auto o1 = model.forward(bi, btgt);
    auto o2 = model2.forward(bi, btgt);
    auto rd = (o1 - o2).abs().max().item<float>();
    if (!std::isfinite(rd) || rd > 1e-4f) {
        std::cerr << "checkpoint roundtrip failed rd=" << rd << "\n"; return 1;
    }
    std::remove(tmp_path.c_str());
    std::cout << "SELFTEST_CHECKPOINT_OK max_diff=" << rd << "\n";
    std::cout << "BITFIRST_SELFTEST_OK\n";
    return 0;
}

// ---------------------------------- main -------------------------------------
int main(int argc, char** argv) {
    string mode = "selftest";
    string device_s = "cpu";
    string raw_path, out_path, resume_path;
    int64_t excl_lo = 17500000, excl_hi = 17508192, holdout = 2000000;
    Cfg cfg;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        auto next = [&](const char* name) -> string {
            if (i + 1 >= argc) { std::cerr << "missing " << name << "\n"; exit(2); }
            return argv[++i];
        };
        if (a == "selftest" || a == "train" || a == "eval" || a == "inspect") mode = a;
        else if (a == "--device") device_s = next("--device");
        else if (a == "--raw") raw_path = next("--raw");
        else if (a == "--out") out_path = next("--out");
        else if (a == "--resume") resume_path = next("--resume");
        else if (a == "--steps") cfg.steps = std::stoi(next("--steps"));
        else if (a == "--batch") cfg.batch = std::stoi(next("--batch"));
        else if (a == "--seq") cfg.seq = std::stoi(next("--seq"));
        else if (a == "--eval-every") cfg.eval_every = std::stoi(next("--eval-every"));
        else if (a == "--lr") cfg.lr = std::stof(next("--lr"));
        else if (a == "--weight-decay") cfg.weight_decay = std::stof(next("--weight-decay"));
        else if (a == "--grad-clip") cfg.grad_clip = std::stof(next("--grad-clip"));
        else if (a == "--seed") cfg.seed = std::stoi(next("--seed"));
        else if (a == "--exclude-lo") excl_lo = std::stoll(next("--exclude-lo"));
        else if (a == "--exclude-hi") excl_hi = std::stoll(next("--exclude-hi"));
        else if (a == "--holdout") holdout = std::stoll(next("--holdout"));
        else if (a == "--d-model") cfg.d_model = std::stoi(next("--d-model"));
        else if (a == "--core-layers") cfg.core_layers = std::stoi(next("--core-layers"));
        else if (a == "--lex-concepts") cfg.lex_concepts = std::stoi(next("--lex-concepts"));
        else if (a == "--lex-members") cfg.lex_members = std::stoi(next("--lex-members"));
        else if (a == "--lex-key-dim") cfg.lex_key_dim = std::stoi(next("--lex-key-dim"));
        else { std::cerr << "unknown arg " << a << "\n"; return 2; }
    }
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
    if (mode == "selftest") {
        return selftest(dev, is_cuda);
    }

    Cfg loaded_cfg = cfg;
    std::map<string, Tensor> loaded;
    if (!resume_path.empty()) {
        read_raw_file(resume_path, loaded, loaded_cfg, dev);
    } else if (mode != "train" && mode != "inspect") {
        if (raw_path.empty()) { std::cerr << "--raw required\n"; return 2; }
    }
    if (!resume_path.empty()) cfg = loaded_cfg;
    // CLI overrides after resume config load for train/selftest config fields
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "--steps" && i + 1 < argc) cfg.steps = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) cfg.batch = std::stoi(argv[++i]);
        else if (a == "--seq" && i + 1 < argc) cfg.seq = std::stoi(argv[++i]);
        else if (a == "--eval-every" && i + 1 < argc) cfg.eval_every = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) cfg.lr = std::stof(argv[++i]);
        else if (a == "--weight-decay" && i + 1 < argc) cfg.weight_decay = std::stof(argv[++i]);
        else if (a == "--signore" && i + 1 < argc) ++i;
    }
    BitFirstModel model(cfg, dev);
    if (!resume_path.empty()) {
        for (auto& kv : model.W) {
            if (loaded.count(kv.first)) {
                bool req = is_trainable(kv.first);
                kv.second = loaded[kv.first].detach().clone().to(dev);
                kv.second.set_requires_grad(req);
            }
        }
        std::cout << "RESUMED " << resume_path << "\n";
    }

    if (mode == "inspect") {
        int64_t total = 0;
        for (auto& kv : model.W) {
            std::cout << kv.first << " shape=" << kv.second.sizes()
                      << " trainable=" << (kv.second.requires_grad() ? 1 : 0)
                      << "\n";
            if (kv.second.requires_grad()) total += kv.second.numel();
        }
        std::cout << "TRAINABLE_PARAMS " << total << "\n";
        return 0;
    }

    if (raw_path.empty()) {
        std::cerr << "--raw corpus required for " << mode << "\n"; return 2;
    }
    ByteCorpus corpus;
    if (!corpus.load(raw_path)) { std::cerr << "cannot load " << raw_path << "\n"; return 2; }
    corpus.excl_lo = excl_lo; corpus.excl_hi = excl_hi; corpus.holdout = holdout;
    std::cout << "CORPUS bytes=" << corpus.length << " excl=[" << excl_lo << ","
              << excl_hi << ") holdout=" << holdout << "\n";

    if (mode == "eval") {
        int64_t off = (corpus.length >= 17508192) ? 17500000 : 0;
        int len = (int)std::min<int64_t>(8192, (int64_t)corpus.length - off);
        if (len < 2) { std::cerr << "corpus too short\n"; return 2; }
        double bpb = evaluate_bytes(model, corpus.data, off, len, dev);
        std::cout << "EVAL bpb=" << bpb << "\n";
        return 0;
    }

    AdamW opt(cfg.lr, cfg.weight_decay);
    std::mt19937 rng((uint64_t)cfg.seed);
    double t0 = now_s();
    for (int step = 0; step < cfg.steps; ++step) {
        auto [inp, tgt] = sample_batch(corpus, cfg.batch, cfg.seq, dev, rng);
        auto logits = model.forward(inp, tgt);
        auto loss = torch::binary_cross_entropy_with_logits(logits, tgt);
        if (!torch::isfinite(loss).all().item<bool>()) {
            std::cerr << "NONFINITE_LOSS step=" << step << "\n";
            opt.zero_grad(model.W);
            continue;
        }
        opt.zero_grad(model.W);
        loss.backward();
        opt.update(model.W, cfg.grad_clip);
        if ((step + 1) % cfg.eval_every == 0 || step == cfg.steps - 1) {
            double bpb = -1.0;
            torch::NoGradGuard ng;
            if (corpus.length >= 17508192) bpb = evaluate_bytes(model, corpus.data, 17500000, 8192, dev);
            double loss_bpb = loss.item<double>() / std::log(2.0);
            std::cout << "STEP " << (step + 1) << " loss_bpb=" << loss_bpb;
            if (bpb >= 0) std::cout << " calib_bpb=" << bpb;
            std::cout << " sec=" << (now_s() - t0) << std::endl;
        }
    }
    if (!out_path.empty()) {
        auto snap = model.W;
        snap["__cfg"] = torch::tensor(cfg.to_i64(),
                                      torch::TensorOptions().dtype(torch::kInt64));
        write_raw_file(out_path, snap);
        std::cout << "SAVED " << out_path << "\n";
    }
    return 0;
}
