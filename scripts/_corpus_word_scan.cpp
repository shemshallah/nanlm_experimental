#include <bits/stdc++.h>
using namespace std;
static inline bool is_bnd(unsigned char c){
 return c==' '||c=='\n'||c=='\r'||c=='\t'||c=='.'||c==','||c==';'||c==':'||c=='!'||c=='?'||c=='('||c==')'||c=='['||c==']'||c=='{'||c=='}'||c=='<'||c=='>'||c=='"';
}
static inline uint64_t hash_range(const uint8_t* s,int a,int b){
 uint64_t h=0; for(int i=a;i<b;i++) h=h*257ULL+(uint64_t)s[i]+1ULL; return h;
}
int main(int argc,char**argv){
 if(argc<10){fprintf(stderr,"usage: corpus ex_lo ex_hi holdout K betas query_bin T out_prefix\n");return 1;}
 const char* corpus_path=argv[1]; long long ex_lo=atoll(argv[2]), ex_hi=atoll(argv[3]), holdout=atoll(argv[4]); int K=atoi(argv[5]);
 vector<double> betas; {string s=argv[6]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) betas.push_back(stod(t));}
 const char* qpath=argv[7]; int T=atoi(argv[8]); string prefix=argv[9];
 ifstream fc(corpus_path,ios::binary|ios::ate); long long clen=fc.tellg(); fc.seekg(0);
 vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(),clen);
 ifstream fq(qpath,ios::binary|ios::ate); long long qbytes=fq.tellg(); fq.seekg(0);
 int B=(int)(qbytes/T); if((long long)B*T!=qbytes){fprintf(stderr,"query size not multiple of T\n");return 1;}
 vector<uint8_t> calib(qbytes); fq.read((char*)calib.data(),qbytes);
 int NB=B*T; int nbeta=betas.size();
 vector<vector<float>> outs(nbeta, vector<float>(NB*8,0.0f));
 vector<int32_t> meta(NB,0);
 unordered_map<uint64_t,int> mp; mp.reserve(20000);
 vector<int> qlen(NB,0);
 for(int b=0;b<B;b++){
  const uint8_t* s=&calib[b*T];
  for(int i=1;i<T;i++){
   int a=i;
   while(a>0 && i-a<K && !is_bnd(s[a-1])) a--;
   // prefix is s[a:i]; only non-empty if s[i-1] is word char
   if(a==i) continue;
   uint64_t h=hash_range(s,a,i);
   auto it=mp.find(h); int id;
   if(it==mp.end()){ id=(int)mp.size(); mp.emplace(h,id); } else id=it->second;
   qlen[b*T+i]=id; // temporarily store id; length stored below in meta? keep separate len map
   // save prefix length by encoding separately? use another vector
   // We'll fill meta order from an auxiliary array of lengths per id
  }
 }
 // Need per-id max length? prefix length varies by query position; store query length per position separately
 vector<uint8_t> q_lens(NB,0);
 for(int b=0;b<B;b++){
  const uint8_t* s=&calib[b*T];
  for(int i=1;i<T;i++){
   int a=i; while(a>0 && i-a<K && !is_bnd(s[a-1])) a--;
   if(a==i) continue;
   q_lens[b*T+i]=(uint8_t)min(K,i-a);
  }
 }
 int nk=(int)mp.size(); if(nk==0){fprintf(stderr,"no word keys\n");return 1;}
 const uint32_t BM=(1u<<22); vector<uint64_t> bloom((BM+63)/64,0);
 auto bh=[&](uint64_t x){ return (uint32_t)((x ^ (x>>33) ^ (x>>17))*0x9E3779B97F4A7C15ULL & (BM-1)); };
 for(auto &kv: mp){ uint32_t x=bh(kv.first); bloom[x>>6] |= (1ULL<<(x&63)); }
 vector<uint32_t> counts((size_t)nk*256,0);
 long long limit=clen-holdout;
 auto lookup_boundary = [&](const vector<uint8_t>& corp, long long ex_lo, long long ex_hi){
  long long word_start=0;
  for(long long pos=0; pos<limit; pos++){
   int a=(int)max<long long>(word_start, pos-K);
   if(a<(int)pos){
    bool bad = (pos >= ex_lo && word_start < ex_hi) || (word_start>=ex_lo && word_start<ex_hi);
    if(!bad){
     uint64_t h=hash_range(corp.data(),a,(int)pos);
     uint32_t x=bh(h);
     if(bloom[x>>6] & (1ULL<<(x&63))){
      auto it=mp.find(h);
      if(it!=mp.end()) counts[(size_t)it->second*256 + corp[pos]]++;
     }
    }
   }
   if(is_bnd(corp[pos])) word_start=pos+1;
  }
 };
 lookup_boundary(corpus,ex_lo,ex_hi);
 long long total_matched=0;
 for(int b=0;b<B;b++){
  for(int i=1;i<T;i++){
   int id=qlen[b*T+i]; if(id<0) continue;
   // find id? we lost id when q_lens computed; instead recover id by hashing again
   // simpler recompute below
  }
 }
 // Recompute query ids and fill
 for(int b=0;b<B;b++){
  const uint8_t* s=&calib[b*T];
  for(int i=1;i<T;i++){
   int a=i; while(a>0 && i-a<K && !is_bnd(s[a-1])) a--;
   if(a==i) continue;
   uint64_t h=hash_range(s,a,i);
   auto it=mp.find(h); if(it==mp.end()) continue; int id=it->second;
   if(meta[b*T+i]!=0) continue;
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
    double beta=betas[bi]; int pfx2=0;
    for(int bit=0;bit<8;bit++){
     double p1=(m1s[bit]+beta)/(m0s[bit]+m1s[bit]+2.0*beta);
     if(p1<1e-7)p1=1e-7; if(p1>1-1e-7)p1=1-1e-7;
     double full=log(p1/(1-p1)); if(full<-8)full=-8; if(full>8)full=8;
     outs[bi][(size_t)(b*T+i)*8+bit]=(float)full;
     pfx2=(pfx2<<1)|((y>>(7-bit))&1);
    }
   }
   uint32_t cval=tot>0xffffff?0xffffff:tot;
   meta[b*T+i]=(int32_t)(((int)q_lens[b*T+i]<<24)|cval);
   total_matched++;
  }
 }
 for(int bi=0;bi<nbeta;bi++){
  string fn=prefix+"_b"+to_string(bi)+".f32";
  ofstream fo(fn,ios::binary); fo.write((char*)outs[bi].data(),outs[bi].size()*sizeof(float));
 }
 {ofstream fm(prefix+"_meta.i32",ios::binary); fm.write((char*)meta.data(),meta.size()*sizeof(int32_t));}
 fprintf(stderr,"DONE matched=%lld nkeys=%d N=%d\n",total_matched,nk,B);
 return 0;
}
