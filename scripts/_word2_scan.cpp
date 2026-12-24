#include <bits/stdc++.h>
using namespace std;
static const uint64_t BASE=257ULL;
static inline bool is_bnd(unsigned char c){
 return c==' '||c=='\n'||c=='\r'||c=='\t'||c=='.'||c==','||c==';'||c==':'||c=='!'||c=='?'||c=='('||c==')'||c=='['||c==']'||c=='{'||c=='}'||c=='<'||c=='>'||c=='"';
}
static inline uint64_t mix64(uint64_t x){
 x += 0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
struct WState {
 uint64_t prev_hash=0, cur_hash=0;
 int cur_len=0, ring_pos=0;
 long long cur_start=0, prev_start=0, prev_end=0;
 bool active=false;
 uint8_t ring[64];
};
static void advance_state(WState& st, uint8_t c, long long pos, int K, uint64_t powK1){
 if(is_bnd(c)){
  if(st.active){
   st.prev_hash=st.cur_hash;
   st.prev_start=st.cur_start; st.prev_end=pos;
  }
  st.active=false; st.cur_hash=0; st.cur_len=0; st.ring_pos=0;
 } else {
  if(!st.active){ st.active=true; st.cur_hash=0; st.cur_len=0; st.ring_pos=0; st.cur_start=pos; }
  if(st.cur_len<K){
   st.ring[st.ring_pos]=c; st.ring_pos=(st.ring_pos+1)%K; st.cur_len++;
   st.cur_hash=st.cur_hash*BASE+(uint64_t)c+1ULL;
  } else {
   uint8_t old=st.ring[st.ring_pos];
   st.ring[st.ring_pos]=c; st.ring_pos=(st.ring_pos+1)%K;
   st.cur_hash=(st.cur_hash-(uint64_t)(old+1)*powK1)*BASE+(uint64_t)c+1ULL;
  }
 }
}
static inline uint64_t make_key(const WState& st){
 return mix64(st.prev_hash) ^ (mix64(st.cur_hash+0x517cc1b727220a95ULL) + 0x9e3779b97f4a7c15ULL + ((st.prev_hash<<6) ^ (st.cur_hash>>2)));
}
int main(int argc,char**argv){
 if(argc<9){fprintf(stderr,"usage: corpus calib_lo calib_hi holdout K betas out_prefix calib_bin\n");return 1;}
 const char* corpus_path=argv[1]; long long ex_lo=atoll(argv[2]), ex_hi=atoll(argv[3]), holdout=atoll(argv[4]); int K=atoi(argv[5]);
 vector<double> betas; {string s=argv[6]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) betas.push_back(stod(t));}
 string prefix=argv[7]; const char* calib_path=argv[8];
 uint64_t powK1=1; for(int i=0;i<K-1;i++) powK1*=BASE;
 ifstream fc(corpus_path,ios::binary|ios::ate); long long clen=fc.tellg(); fc.seekg(0);
 vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(),clen);
 const int B=4,T=2048; vector<uint8_t> calib(B*T);
 {ifstream f(calib_path,ios::binary); f.read((char*)calib.data(),B*T); if(!f){fprintf(stderr,"no calib.bin\n");return 1;}}
 int NB=B*T; int nbeta=betas.size();
 vector<vector<float>> outs(nbeta, vector<float>(NB*8,0.0f));
 vector<int32_t> meta(NB,0);
 unordered_map<uint64_t,int> mp; mp.reserve(20000);
 vector<int> qid(NB,-1); vector<uint8_t> q_plen(NB,0);
 for(int b=0;b<B;b++){
  WState st; const uint8_t* s=&calib[b*T];
  advance_state(st,s[0],0,K,powK1);
  for(int i=1;i<T;i++){
   if(st.prev_hash!=0 || st.cur_hash!=0){
    uint64_t key=make_key(st);
    auto it=mp.find(key); int id;
    if(it==mp.end()){ id=(int)mp.size(); mp.emplace(key,id); } else id=it->second;
    qid[b*T+i]=id; q_plen[b*T+i]=(uint8_t)min(16,st.cur_len);
   }
   advance_state(st,s[i],i,K,powK1);
  }
 }
 int nk=(int)mp.size();
 const uint32_t BM=(1u<<22); vector<uint64_t> bloom((BM+63)/64,0);
 auto bh=[&](uint64_t x){ return (uint32_t)((mix64(x)) & (BM-1)); };
 for(auto &kv: mp){ uint32_t x=bh(kv.first); bloom[x>>6] |= (1ULL<<(x&63)); }
 vector<uint32_t> counts((size_t)max(1,nk)*256,0);
 long long limit=clen-holdout;
 {
  WState st;
  for(long long pos=0; pos<limit; pos++){
   if((st.prev_hash!=0 || st.cur_hash!=0) && pos>=1){
    long long a = st.active ? max(st.cur_start, pos-(long long)K) : pos;
    bool bad = (pos>=ex_lo && pos<ex_hi)
      || (pos>ex_lo && a<ex_hi && st.active)
      || (st.prev_end>ex_lo && st.prev_start<ex_hi);
    if(!bad){
     uint64_t key=make_key(st);
     uint32_t x=bh(key);
     if(bloom[x>>6] & (1ULL<<(x&63))){
      auto it=mp.find(key);
      if(it!=mp.end()) counts[(size_t)it->second*256 + corpus[pos]]++;
     }
    }
   }
   advance_state(st,corpus[pos],pos,K,powK1);
  }
 }
 long long matched=0;
 for(int b=0;b<B;b++){
  for(int i=1;i<T;i++){
   int id=qid[b*T+i]; if(id<0) continue;
   uint32_t* cnt=&counts[(size_t)id*256];
   uint32_t tot=0; for(int k=0;k<256;k++) tot+=cnt[k];
   if(tot==0) continue;
   uint64_t cum[257]; cum[0]=0; for(int k=0;k<256;k++) cum[k+1]=cum[k]+cnt[k];
   int y=calib[b*T+i]; int pfx=0; double m0s[8],m1s[8];
   for(int bit=0;bit<8;bit++){
    int width=1<<(8-bit); int lo=pfx*width; int mid=lo+(width>>1); int hi=lo+width;
    m0s[bit]=(double)(cum[mid]-cum[lo]); m1s[bit]=(double)(cum[hi]-cum[mid]);
    pfx=(pfx<<1)|((y>>(7-bit))&1);
   }
   for(int bi=0;bi<nbeta;bi++){
    double beta=betas[bi]; int pf=0;
    for(int bit=0;bit<8;bit++){
     double p1=(m1s[bit]+beta)/(m0s[bit]+m1s[bit]+2.0*beta);
     if(p1<1e-7)p1=1e-7; if(p1>1-1e-7)p1=1-1e-7;
     double full=log(p1/(1-p1)); if(full<-8)full=-8; if(full>8)full=8;
     outs[bi][(size_t)(b*T+i)*8+bit]=(float)full;
     pf=(pf<<1)|((y>>(7-bit))&1);
    }
   }
   uint32_t cval=tot>0xffffff?0xffffff:tot;
   meta[b*T+i]=(int32_t)(((int)q_plen[b*T+i]<<24)|cval);
   matched++;
  }
 }
 for(int bi=0;bi<nbeta;bi++){
  string fn=prefix+"_b"+to_string(bi)+".f32";
  ofstream fo(fn,ios::binary); fo.write((char*)outs[bi].data(),outs[bi].size()*sizeof(float));
 }
 {ofstream fm(prefix+"_meta.i32",ios::binary); fm.write((char*)meta.data(),meta.size()*sizeof(int32_t));}
 fprintf(stderr,"DONE matched=%lld nkeys=%d\n",matched,nk);
 return 0;
}
