#include <bits/stdc++.h>
using namespace std;
int main(int argc,char**argv){
 if(argc<9){fprintf(stderr,"usage: corpus calib_lo calib_hi holdout orders betas out_prefix calib_bin\n");return 1;}
 const char* corpus_path=argv[1];
 long long ex_lo=atoll(argv[2]), ex_hi=atoll(argv[3]), holdout=atoll(argv[4]);
 vector<int> orders; {string s=argv[5]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) orders.push_back(stoi(t));}
 vector<double> betas; {string s=argv[6]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) betas.push_back(stod(t));}
 string prefix=argv[7]; const char* calib_path=argv[8];
 ifstream fc(corpus_path, ios::binary|ios::ate); long long clen=fc.tellg(); fc.seekg(0);
 vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(),clen);
 const int B=4,T=2048;
 vector<uint8_t> calib(B*T);
 {ifstream f(calib_path,ios::binary); f.read((char*)calib.data(),B*T); if(!f){fprintf(stderr,"no calib.bin\n");return 1;}}
 vector<uint64_t> pow257(64); pow257[0]=1; for(int i=1;i<64;i++) pow257[i]=pow257[i-1]*257ULL;
 int NB=B*T; int nbeta=betas.size();
 vector<vector<float>> outs(nbeta, vector<float>(NB*8,0.0f));
 vector<int32_t> meta(NB,0);
 long long total_matched=0; double sum_match_len=0;
 for(int L: orders){
  if(L>=T) continue;
  unordered_map<uint64_t,int> mp; mp.reserve(B*(T-L)+10);
  vector<int> qid(NB,-1);
  for(int b=0;b<B;b++){
   uint64_t h=0; const uint8_t* s=&calib[b*T];
   for(int i=0;i<L;i++) h=h*257ULL + s[i];
   for(int i=L;i<T;i++){
    auto it=mp.find(h);
    int id;
    if(it==mp.end()){ id=(int)mp.size(); mp.emplace(h,id); } else id=it->second;
    qid[b*T+i]=id;
    if(i+1<T) h=(h - (uint64_t)s[i-L]*pow257[L-1])*257ULL + (uint64_t)s[i];
   }
  }
  int nk=(int)mp.size(); if(nk==0) continue;
  const uint32_t BM=(1u<<22);
  vector<uint64_t> bloom((BM+63)/64,0);
  auto bh=[&](uint64_t x){ return (uint32_t)((x ^ (x>>33) ^ (x>>17))*0x9E3779B97F4A7C15ULL & (BM-1)); };
  for(auto &kv: mp){ uint32_t x=bh(kv.first); bloom[x>>6] |= (1ULL<<(x&63)); }
  vector<uint32_t> counts((size_t)nk*256,0);
  long long limit=clen-holdout;
  if(limit<=L) continue;
  uint64_t h=0; for(int i=0;i<L;i++) h=h*257ULL + corpus[i];
  for(long long pos=L; pos<limit; pos++){
   bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
   if(!bad){
    uint32_t x=bh(h);
    if(bloom[x>>6] & (1ULL<<(x&63))){
     auto it=mp.find(h);
     if(it!=mp.end()){ counts[(size_t)it->second*256 + corpus[pos]]++; }
    }
   }
   if(pos+1<limit) h=(h - (uint64_t)corpus[pos-L]*pow257[L-1])*257ULL + (uint64_t)corpus[pos];
  }
  for(int b=0;b<B;b++){
   for(int i=L;i<T;i++){
    int id=qid[b*T+i]; if(id<0) continue;
    if(meta[b*T+i]!=0) continue;
    uint32_t* cnt=&counts[(size_t)id*256];
    uint32_t tot=0; for(int k=0;k<256;k++) tot+=cnt[k];
    if(tot==0) continue;
    uint64_t cum[257]; cum[0]=0; for(int k=0;k<256;k++) cum[k+1]=cum[k]+cnt[k];
    int y=calib[b*T+i];
    int prefix_id=0;
    double m0s[8],m1s[8];
    for(int bit=0;bit<8;bit++){
     int width=1<<(8-bit); int lo=prefix_id*width; int mid=lo+(width>>1); int hi=lo+width;
     m0s[bit]=(double)(cum[mid]-cum[lo]); m1s[bit]=(double)(cum[hi]-cum[mid]);
     prefix_id=(prefix_id<<1)|((y>>(7-bit))&1);
    }
    for(int bi=0;bi<nbeta;bi++){
     double beta=betas[bi]; int pfx=0;
     for(int bit=0;bit<8;bit++){
      double p1=(m1s[bit]+beta)/(m0s[bit]+m1s[bit]+2.0*beta);
      if(p1<1e-7)p1=1e-7; if(p1>1-1e-7)p1=1-1e-7;
      double full=log(p1/(1-p1)); if(full<-8)full=-8; if(full>8)full=8;
      outs[bi][(size_t)(b*T+i)*8+bit]=(float)full;
     }
    }
    uint32_t cval = tot>0xffffff?0xffffff:tot;
    meta[b*T+i]=(int32_t)((L<<24)|cval);
    total_matched++; sum_match_len+=L;
   }
  }
  fprintf(stderr,"order %d keys %d matched_so_far %lld\n",L,nk,total_matched);
 }
 for(int bi=0;bi<nbeta;bi++){
  string fn=prefix+"_b"+to_string(bi)+".f32";
  ofstream fo(fn,ios::binary); fo.write((char*)outs[bi].data(),outs[bi].size()*sizeof(float));
 }
 {ofstream fm(prefix+"_meta.i32",ios::binary); fm.write((char*)meta.data(),meta.size()*sizeof(int32_t));}
 fprintf(stderr,"DONE matched=%lld avg_order=%.2f\n",total_matched,total_matched?sum_match_len/total_matched:0);
 return 0;
}
