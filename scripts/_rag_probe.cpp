#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using u64=uint64_t; using u32=uint32_t; using u16=uint16_t; using u8=uint8_t;

static const char* CORPUS="/home/ubuntu/data/v3data/wiki.train.raw";
static const long long CAL_LO=17500000LL, CAL_HI=17508192LL, HOLDOUT=2000000LL;
static inline bool is_sep(u8 c){ return c==' '||c=='\n'||c=='\r'||c=='\t'; }
static inline u64 tok_hash(const u8* p, int a, int b){
    u64 h=1469598103934665603ULL;
    for(int i=a;i<b;i++){ h^=(u64)p[i]; h*=1099511628211ULL; }
    return h ? h : 1;
}
static inline u64 mix64(u64 x){ x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31); }
struct WState {
    u64 cur=0,prev1=0,prev2=0; int tok_len=0;
    bool has_prev1=false,has_prev2=false;
    void step(u8 c, int K){
        if(is_sep(c)){
            if(tok_len>0){ prev2=prev1; has_prev2=has_prev1; prev1=cur; has_prev1=true; cur=0; tok_len=0; }
        } else {
            if(tok_len<K){ cur=cur*257ULL+(u64)c+1ULL; tok_len++; }
        }
    }
    bool key_prefix(u64& k) const { if(tok_len==0) return false; k=cur; return true; }
    bool key_bigram(u64& k) const {
        if(tok_len==0 && !has_prev1) return false;
        k=mix64(prev1+0x517cc1b727220a95ULL) ^ (mix64(cur+0x9e3779b97f4a7c15ULL)+((prev1<<6)^(cur>>2)));
        return true;
    }
    bool key_trigram(u64& k) const {
        if(tok_len==0 && !has_prev1 && !has_prev2) return false;
        u64 h2=mix64(prev2+0x2545f4914f6cdd1dULL), h1=mix64(prev1+0x517cc1b727220a95ULL), h0=mix64(cur+0x9e3779b97f4a7c15ULL);
        k=mix64(h2^(h1*0x9e3779b97f4a7c15ULL)^(h0+((h2<<7)^(h1>>3))));
        return true;
    }
};
struct CountMap {
    unordered_map<u64,int> mp;
    vector<u32> cnt; // id*256
    vector<int> tot, dist;
    int get_id(u64 h){ auto it=mp.find(h); if(it!=mp.end()) return it->second; int id=mp.size(); mp.emplace(h,id); cnt.resize((size_t)(id+1)*256,0); tot.push_back(0); dist.push_back(0); return id; }
    void add(u64 h, u8 b){ int id=get_id(h); u32* c=&cnt[(size_t)id*256]; if(c[b]++==0) dist[id]++; tot[id]++; }
    int find(u64 h) const { auto it=mp.find(h); return it==mp.end()?-1:it->second; }
};
struct Post { int doc; u16 tf; };
static inline void apply_counts(vector<float>& p, const vector<Post>& pl, const vector<int>* q? ) {}

int main(int argc, char** argv){
    int CHUNK = argc>1 ? atoi(argv[1]) : 64;
    int WIN   = argc>2 ? atoi(argv[2]) : 512;
    int TOPK  = argc>3 ? atoi(argv[3]) : 8;
    int NEG_WORD = argc>4 ? atoi(argv[4]) : 4;
    int MAXDF = 20000;
    const char* OUT = argc>5 ? argv[5] : "/home/ubuntu/data/rag_bits.bin";
    long long t0=time(0);
    ifstream fc(CORPUS, ios::binary|ios::ate);
    long long clen=fc.tellg(); fc.seekg(0);
    vector<u8> corpus(clen); fc.read((char*)corpus.data(), clen);
    long long qlen = CAL_HI-CAL_LO;
    vector<u8> query(corpus.begin()+CAL_LO, corpus.begin()+CAL_HI);
    const int P=512, STRIDE=512;
    long long n_docs_total = clen / STRIDE;
    long long limit = clen - HOLDOUT;
    auto doc_valid = [&](long long d)->bool { long long off=d*STRIDE; if(off+P>limit) return false; if(off+P>CAL_LO && off<CAL_HI) return false; return true; };
    // query token vocab
    unordered_map<u64,int> vocab; vector<int> vlen;
    int T=(int)qlen;
    { vector<pair<u64,int>> toks; int i=0; while(i<T){ if(is_sep(query[i])){i++;continue;} int a=i; while(i<T && !is_sep(query[i])) i++; if(i-a>=3){ u64 h=tok_hash(query.data(),a,i); if(!vocab.count(h)){ int id=vocab.size(); vocab[h]=id; vlen.push_back(i-a);} } } }
    int V=vocab.size();
    printf("corpus %lld docs %lld vocab %d\n", clen, n_docs_total, V); fflush(stdout);
    vector<int> df(V,0); vector<char> keep(V,0);
    { vector<int> local; local.reserve(256);
      for(long long d=0; d<n_docs_total; d++){
        if(!doc_valid(d)) continue;
        const u8* s=&corpus[(size_t)d*STRIDE];
        local.clear(); int i=0;
        while(i<P){ if(is_sep(s[i])){i++;continue;} int a=i; while(i<P && !is_sep(s[i])) i++; if(i-a>=3){ u64 h=tok_hash(s,a,i); auto it=vocab.find(h); if(it!=vocab.end()) local.push_back(it->second); } }
        sort(local.begin(), local.end()); local.erase(unique(local.begin(), local.end()), local.end());
        for(int id: local) df[id]++;
      }
    }
    for(int i=0;i<V;i++) if(df[i]>0 && df[i]<=MAXDF) keep[i]=1;
    vector<long long> df_valid(V,0); long long Ndocs=0;
    for(long long d=0; d<n_docs_total; d++) if(doc_valid(d)) Ndocs++;
    vector<vector<Post>> postings(V);
    { vector<pair<int,int>> loc; loc.reserve(256);
      for(long long d=0; d<n_docs_total; d++){
        if(!doc_valid(d)) continue;
        const u8* s=&corpus[(size_t)d*STRIDE];
        loc.clear(); int i=0;
        while(i<P){ if(is_sep(s[i])){i++;continue;} int a=i; while(i<P && !is_sep(s[i])) i++; if(i-a>=3){ u64 h=tok_hash(s,a,i); auto it=vocab.find(h); if(it!=vocab.end() && keep[it->second]) loc.push_back({it->second, 0}); } }
        sort(loc.begin(), loc.end(), [](auto&a,auto&b){return a.first<b.first;});
        for(size_t j=0;j<loc.size();){ size_t k=j; while(k<loc.size() && loc[k].first==loc[j].first) k++; int id=loc[j].first; int tf=(int)(k-j); if(tf>65535) tf=65535; postings[id].push_back({(int)d,(u16)tf}); j=k; }
      }
    }
    vector<double> idf(V,0);
    for(int i=0;i<V;i++) if(keep[i] && !postings[i].empty()){ idf[i]=log((double)(Ndocs - postings[i].size()+0.5)/(postings[i].size()+0.5)+1.0); }
    printf("index built docs_valid %lld sec %ld\n", Ndocs, time(0)-t0); fflush(stdout);
    // global unigram over corpus excluding calib span & holdout
    array<double,256> ug; ug.fill(0.5);
    for(long long i=0;i<limit;i++){ if(i>=CAL_LO && i<CAL_HI) continue; ug[corpus[i]]+=1.0; }
    double us=0; for(double x:ug) us+=x;
    vector<float> unigram(256); for(int v=0;v<256;v++) unigram[v]=(float)(ug[v]/us);
    // output bits 3 channels: local word, local char, combined
    const int NCH=3;
    vector<float> out_bits((size_t)NCH*T*8, 0.0f);
    vector<int> out_meta(T, 0);
    // rolling suffix hashes for char contexts on query stream: we compute on fly using query bytes before t
    const int ORDS[]={1,2,3,4,6,8,12,16,24,32};
    const int NORD=10;
    vector<u64> pow257(64); pow257[0]=1; for(int i=1;i<64;i++) pow257[i]=pow257[i-1]*257ULL;
    vector<float> scores(Ndocs, 0.0f); vector<int> touched;
    vector<u8> locbuf; locbuf.reserve(TOPK*P);
    vector<vector<u64>> q_hashes; q_hashes.assign(128,{});
    // precompute query token ids per prefix? do per chunk
    WState qstate;
    long long pos=0;
    vector<long long> docoffsets;
    long long docs_with_any=0, positions_with_word=0, positions_with_char=0;
    double t_ret=0, t_loc=0;
    for(long long cs=0; cs<T; cs+=CHUNK){
        long long ce=min((long long)T, cs+CHUNK);
        long long ts=time(0);
        // retrieval query
        vector<int> qterms; vector<int> qtf;
        long long qs=max(0LL, cs-WIN);
        { unordered_map<int,int> tfm; int i=(int)qs; long long qe=cs;
          while(i<qe){ if(is_sep(query[i])){i++;continue;} int a=i; while(i<qe && !is_sep(query[i])) i++; if(i-a>=3){ u64 h=tok_hash(query.data(),a,i); auto it=vocab.find(h); if(it!=vocab.end()){ int id=it->second; if(!postings[id].empty()){ auto jt=tfm.find(id); if(jt==tfm.end()) tfm[id]=1; else jt->second++; } } } }
          for(auto& kv: tfm){ qterms.push_back(kv.first); qtf.push_back(kv.second); }
        }
        touched.clear();
        for(size_t ti=0; ti<qterms.size(); ti++){
            int id=qterms[ti]; double w=idf[id]; auto& pl=postings[id];
            for(const auto& po: pl){
                int d=po.doc; double tf=po.tf; double sc=w*(tf*2.2)/(tf+1.2);
                if(scores[d]==0.0f) touched.push_back(d);
                scores[d]+=(float)sc;
            }
        }
        // top-k docs
        vector<pair<float,int>> cand; cand.reserve(touched.size());
        for(int d: touched) cand.push_back({scores[d],d});
        for(int d: touched) scores[d]=0.0f;
        int K=TOPK;
        if((int)cand.size()>K){ nth_element(cand.begin(), cand.begin()+K, cand.end(), [](auto&a,auto&b){return a.first>b.first;}); cand.resize(K); }
        sort(cand.begin(), cand.end(), [](auto&a,auto&b){return a.first>b.first;});
        locbuf.clear();
        for(auto& pr: cand){ long long off=(long long)pr.second*STRIDE; locbuf.insert(locbuf.end(), corpus.begin()+off, corpus.begin()+off+P); }
        if(!locbuf.empty()) docs_with_any++;
        // local counts
        CountMap wpre, wbig, wtri, cctx[NORD];
        { WState st; int i=0; int n=locbuf.size();
          while(i<n){
            u64 k;
            if(st.key_prefix(k)) wpre.add(k, locbuf[i]);
            if(st.key_bigram(k)) wbig.add(k, locbuf[i]);
            if(st.key_trigram(k)) wtri.add(k, locbuf[i]);
            for(int oi=0; oi<NORD; oi++){ int L=ORDS[oi]; if(i>=L){ u64 h=0; for(int j=i-L;j<i;j++) h=h*257ULL+(u64)locbuf[j]; cctx[oi].add(h, locbuf[i]); } }
            st.step(locbuf[i], 16);
            i++;
          }
        }
        long long tl=time(0);
        // process chunk positions sequentially; qstate must reflect query bytes < cs (we need maintain qstate before cs; we haven't advanced it yet; initialize before loop)
        // For simplicity maintain qstate updated each byte in main loop below.
        // But qstate currently advanced only in main loop; ensure at cs start it is ready.
        for(long long t=cs; t<ce; t++){
            vector<float> p0=unigram, p1=unigram, p2=unigram;
            int cov=0, bestord=0;
            // local char contexts from query suffix before t
            for(int oi=0; oi<NORD; oi++){
                int L=ORDS[oi]; if(t<L) continue;
                u64 h=0; for(int j=t-L;j<t;j++) h=h*257ULL+(u64)query[j];
                int id=cctx[oi].find(h); if(id<0) continue;
                int tot=cctx[oi].tot[id]; if(tot<=0) continue;
                int dist=cctx[oi].dist[id]; double al=32.0*(double)dist; double inv=1.0/((double)tot+al);
                const u32* cnt=&cctx[oi].cnt[(size_t)id*256];
                for(int v=0;v<256;v++) p1[v]=(float)(((double)cnt[v]+al*(double)p1[v])*inv);
                cov+=tot; if(L>bestord) bestord=L;
            }
            // local word contexts (prefix/bigram/trigram) from qstate BEFORE consuming query[t]
            { u64 k; double alw=fabs((double)NEG_WORD);
              if(qstate.key_prefix(k)){ int id=wpre.find(k); if(id>=0){ int tot=wpre.tot[id]; if(tot>0){ int dist=wpre.dist[id]; double al=alw*dist; double inv=1.0/(tot+al); const u32* cnt=&wpre.cnt[(size_t)id*256]; for(int v=0;v<256;v++){ p0[v]=(float)(((double)cnt[v]+al*p0[v])*inv); p2[v]=(float)(((double)cnt[v]+al*p2[v])*inv);} cov+=tot; if(qstate.tok_len>bestord) bestord=qstate.tok_len; } } }
              if(qstate.key_bigram(k)){ int id=wbig.find(k); if(id>=0){ int tot=wbig.tot[id]; if(tot>0){ int dist=wbig.dist[id]; double al=alw*dist; double inv=1.0/(tot+al); const u32* cnt=&wbig.cnt[(size_t)id*256]; for(int v=0;v<256;v++){ p0[v]=(float)(((double)cnt[v]+al*p0[v])*inv); p2[v]=(float)(((double)cnt[v]+al*p2[v])*inv);} cov+=tot; } } }
              if(qstate.key_trigram(k)){ int id=wtri.find(k); if(id>=0){ int tot=wtri.tot[id]; if(tot>0){ int dist=wtri.dist[id]; double al=alw*dist; double inv=1.0/(tot+al); const u32* cnt=&wtri.cnt[(size_t)id*256]; for(int v=0;v<256;v++){ p0[v]=(float)(((double)cnt[v]+al*p0[v])*inv); p2[v]=(float)(((double)cnt[v]+al*p2[v])*inv);} cov+=tot; } } }
            }
            // combined: p2 currently word only; add local char on top of p2
            { vector<float> pc=unigram;
              for(int oi=0; oi<NORD; oi++){ int L=ORDS[oi]; if(t<L) continue; u64 h=0; for(int j=t-L;j<t;j++) h=h*257ULL+(u64)query[j]; int id=cctx[oi].find(h); if(id<0) continue; int tot=cctx[oi].tot[id]; if(tot<=0) continue; int dist=cctx[oi].dist[id]; double al=32.0*(double)dist; double inv=1.0/((double)tot+al); const u32* cnt=&cctx[oi].cnt[(size_t)id*256]; for(int v=0;v<256;v++) pc[v]=(float)(((double)cnt[v]+al*(double)pc[v])*inv); }
              // apply local word on top
              u64 k; double alw=fabs((double)NEG_WORD);
              auto apply=[&](const CountMap& cm, bool ok){ if(!ok) return; int id=cm.find(k); if(id<0) return; int tot=cm.tot[id]; if(tot<=0) return; int dist=cm.dist[id]; double al=alw*dist; double inv=1.0/(tot+al); const u32* cnt=&cm.cnt[(size_t)id*256]; for(int v=0;v<256;v++) pc[v]=(float)(((double)cnt[v]+al*(double)pc[v])*inv); };
              if(qstate.key_prefix(k)) apply(wpre,true);
              if(qstate.key_bigram(k)) apply(wbig,true);
              if(qstate.key_trigram(k)) apply(wtri,true);
              p2=pc;
            }
            // convert each p channel to conditional bit logits using true target byte prefix
            int y=query[t];
            vector<float>* ps[3]={&p0,&p1,&p2};
            for(int ch=0; ch<3; ch++){
                vector<double> cs257(257); cs257[0]=0; for(int v=0;v<256;v++) cs257[v+1]=cs257[v]+(*ps[ch])[v];
                int pfx=0;
                for(int bit=0;bit<8;bit++){
                    int width=1<<(8-bit), lo=pfx*width, mid=lo+(width>>1), hi=lo+width;
                    double m0=cs257[mid]-cs257[lo], m1=cs257[hi]-cs257[mid];
                    double p1=(m1+1e-9)/(m0+m1+2e-9);
                    if(p1<1e-7) p1=1e-7; if(p1>1.0-1e-7) p1=1.0-1e-7;
                    double full=log(p1/(1.0-p1)); if(full<-8) full=-8; if(full>8) full=8;
                    out_bits[((size_t)ch*T+t)*8+bit]=(float)full;
                    pfx=(pfx<<1)|((y>>(7-bit))&1);
                }
            }
            out_meta[t]=(bestord<<24)|min(cov,0xffffff);
            if(cov>0){ positions_with_word++; if(bestord>=2) positions_with_char++; }
            qstate.step(query[t], 16);
        }
        long long te=time(0); t_ret+=tl-ts; t_loc+=te-tl;
        if((cs/CHUNK)%16==0){ printf("chunk %lld qterms %zu top %zu covpos %lld sec %ld\n", cs/CHUNK, qterms.size(), cand.size(), positions_with_word, time(0)-t0); fflush(stdout); }
    }
    printf("DONE chunks %d sec %ld docs_any %lld pos_cov %lld ret_sec %ld loc_sec %ld\n", (T+CHUNK-1)/CHUNK, time(0)-t0, docs_with_any, positions_with_word, t_ret, t_loc);
    FILE* f=fopen(OUT,"wb"); fwrite(out_bits.data(), sizeof(float), out_bits.size(), f); fwrite(out_meta.data(), sizeof(int), out_meta.size(), f); fclose(f);
    printf("WROTE %s\n", OUT);
    return 0;
}
