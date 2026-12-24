#include <bits/stdc++.h>
using namespace std;
int main(int argc,char**argv){
 if(argc<10){fprintf(stderr,"usage: corpus ex_lo ex_hi holdout orders alphas query_bin T out_prefix\n");return 1;}
 const char* corpus_path=argv[1]; long long ex_lo=atoll(argv[2]), ex_hi=atoll(argv[3]), holdout=atoll(argv[4]);
 vector<int> orders; {string s=argv[5]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) orders.push_back(stoi(t));}
 vector<double> alphas; {string s=argv[6]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) alphas.push_back(stod(t));}
 const char* qpath=argv[7]; int T=atoi(argv[8]); string prefix=argv[9];
 ifstream fq(qpath,ios::binary|ios::ate); long long qbytes=fq.tellg(); fq.seekg(0);
 int N=(int)(qbytes/T); if((long long)N*T!=qbytes){fprintf(stderr,"query size not multiple of T\n");return 1;}
 vector<uint8_t> calib(qbytes); fq.read((char*)calib.data(),qbytes);
 ifstream fc(corpus_path,ios::binary|ios::ate); long long clen=fc.tellg(); fc.seekg(0);
 vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(),clen);
 int NB=N*T; int nalpha=alphas.size();
 vector<vector<float>> probs(nalpha, vector<float>((size_t)NB*256, 1.0f/256.0f));
 vector<int32_t> meta(NB,0);
 vector<uint64_t> pow257(128); pow257[0]=1; for(int i=1;i<128;i++) pow257[i]=pow257[i-1]*257ULL;
 long long limit=clen-holdout;
 for(int L: orders){
  if(L>=T) continue;
  unordered_map<uint64_t,int> mp; mp.reserve((size_t)N*(T-L)+10);
  vector<int> qid(NB,-1);
  for(int b=0;b<N;b++){
   uint64_t h=0; const uint8_t* s=&calib[(size_t)b*T];
   for(int i=0;i<L;i++) h=h*257ULL + s[i];
   for(int i=L;i<T;i++){
    auto it=mp.find(h); int id;
    if(it==mp.end()){ id=(int)mp.size(); mp.emplace(h,id); } else id=it->second;
    qid[(size_t)b*T+i]=id;
    if(i+1<T) h=(h - (uint64_t)s[i-L]*pow257[L-1])*257ULL + s[i];
   }
  }
  int nk=(int)mp.size(); if(nk==0) continue;
  const uint32_t BM=(1u<<23); vector<uint64_t> bloom((BM+63)/64,0);
  auto bh=[&](uint64_t x){ return (uint32_t)((x ^ (x>>33) ^ (x>>17))*0x9E3779B97F4A7C15ULL & (BM-1)); };
  for(auto &kv: mp){ uint32_t x=bh(kv.first); bloom[x>>6] |= (1ULL<<(x&63)); }
  vector<uint32_t> counts((size_t)nk*256,0);
  if(limit>L){
   uint64_t h=0; for(int i=0;i<L;i++) h=h*257ULL + corpus[i];
   for(long long pos=L; pos<limit; pos++){
    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
    if(!bad){
     uint32_t x=bh(h);
     if(bloom[x>>6] & (1ULL<<(x&63))){
      auto it=mp.find(h);
      if(it!=mp.end()) counts[(size_t)it->second*256 + corpus[pos]]++;
     }
    }
    if(pos+1<limit) h=(h - (uint64_t)corpus[pos-L]*pow257[L-1])*257ULL + corpus[pos];
   }
  }
  for(int b=0;b<N;b++){
   for(int i=L;i<T;i++){
    int id=qid[(size_t)b*T+i]; if(id<0) continue;
    uint32_t* cnt=&counts[(size_t)id*256];
    uint32_t tot=0; for(int k=0;k<256;k++) tot+=cnt[k];
    if(tot==0) continue;
    size_t idx=(size_t)b*T+i;
    for(int c=0;c<nalpha;c++){
     float* p=&probs[c][idx*256];
     double inv=1.0/((double)tot+alphas[c]);
     for(int v=0;v<256;v++) p[v]=(float)(((double)cnt[v]+alphas[c]*(double)p[v])*inv);
    }
    uint32_t cval=tot>0xffffff?0xffffff:tot;
    meta[idx]=(int32_t)((L<<24)|cval);
   }
  }
  fprintf(stderr,"order %d keys %d\n",L,nk);
 }
 for(int c=0;c<nalpha;c++){
  vector<float> out((size_t)NB*8,0.0f);
  for(int b=0;b<N;b++){
   for(int i=1;i<T;i++){
    size_t idx=(size_t)b*T+i;
    const float* p=&probs[c][idx*256];
    double cs[257]; cs[0]=0; for(int v=0;v<256;v++) cs[v+1]=cs[v]+(double)p[v];
    int y=calib[idx]; int pfx=0;
    for(int bit=0;bit<8;bit++){
     int width=1<<(8-bit); int lo=pfx*width; int mid=lo+(width>>1); int hi=lo+width;
     double m0=cs[mid]-cs[lo], m1=cs[hi]-cs[mid];
     double p1=(m1+1e-9)/(m0+m1+2e-9);
     if(p1<1e-7)p1=1e-7; if(p1>1-1e-7)p1=1-1e-7;
     double full=log(p1/(1-p1)); if(full<-8)full=-8; if(full>8)full=8;
     out[idx*8+bit]=(float)full;
     pfx=(pfx<<1)|((y>>(7-bit))&1);
    }
   }
  }
  string fn=prefix+"_a"+to_string(c)+".f32";
  ofstream fo(fn,ios::binary); fo.write((char*)out.data(),out.size()*sizeof(float));
 }
 {ofstream fm(prefix+"_meta.i32",ios::binary); fm.write((char*)meta.data(),meta.size()*sizeof(int32_t));}
 fprintf(stderr,"DONE N=%d\n",N);
 return 0;
}
