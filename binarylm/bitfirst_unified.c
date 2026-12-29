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
//   * JSONL self-corpus and WordNet dictionary raw corpus preparation.
//
// Build CPU:
//   g++ -O3 -march=native -std=c++20 -x c++ binarylm/bitfirst_unified.c \
//     -o bitfirst_unified \
//     -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
//     -L$TORCH/lib -Wl,-rpath,$TORCH/lib \
//     -ltorch -ltorch_cpu -lc10 -D_GLIBCXX_USE_CXX11_ABI=1 -pthread
// Build GPU: add -ltorch_cuda -lc10_cuda (requires CUDA-enabled Torch; no
// CUDA toolkit headers are needed because CUDA availability is probed at
// runtime through ATen).
//
// Modes: selftest | prepare-self | prepare-wordnet | inspect | train | eval |
//        write-lexicon

#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/conv1d.h>
#include <ATen/ops/layer_norm.h>
#include <ATen/ops/softplus.h>
#include <algorithm>
#include <cctype>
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
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using torch::Tensor;
using std::string;
using std::vector;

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
        "online-ngram", "online-bayes", "online-mix", "help", "all"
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
    return torch::layer_norm(x, ns, w, b, eps, false);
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
                                  torch::full_like(scores, -1e9f));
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
            ms = torch::where(mv > 0, ms, torch::full_like(ms, -1e9f));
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
            t.data().addcdiv_(mhat, vhat.sqrt() + eps, -lr);
            if (wd > 0) t.data().mul_(1.0f - lr * wd);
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
    AutoCast(bool enable) {
        if (enable) {
            prev = at::autocast::is_autocast_enabled(at::kCUDA);
            at::autocast::set_autocast_enabled(at::kCUDA, true);
            at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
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
