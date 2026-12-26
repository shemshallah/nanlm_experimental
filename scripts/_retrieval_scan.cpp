#include <bits/stdc++.h>
using namespace std;
int main(int argc,char**argv){
 if(argc<8){fprintf(stderr,"usage: corpus calib_lo calib_hi holdout L1,L2,... out_bits out_meta\n");return 1;}
 const char* corpus_path=argv[1];
 long long ex_lo=atoll(argv[2]), ex_hi=atoll(argv[3]), holdout=atoll(argv[4]);
 vector<int> orders; {string s=argv[5]; stringstream ss(s); string t; while(getline(ss,t,',')) if(!t.empty()) orders.push_back(stoi(t));}
 const char* out_bits=argv[6]; const char* out_meta=argv[7];
 // load corpus
 ifstream fc(corpus_path, ios::binary|ios::ate); long long clen=fc.tellg(); fc.seekg(0);
 vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(),clen);
 // calib fixed B=4,T=2048 read from /home/ubuntu/data/calib.bin
 const int B=4,T=2048;
 vector<uint8_t> calib(B*T);
 {ifstream f("/home/ubuntu/data/calib.bin",ios::binary); f.read((char*)calib.data(),B*T); if(!f){fprintf(stderr,"no calib.bin\n");return 1;}}
 // query hash map per order
 vector<uint64_t> pow257(20); pow257[0]=1; for(int i=1;i<20;i++) pow257[i]=pow257[i-1]*257ULL;
 int NB=B*T;
 vector<float> out(NB*8,0.0f);
 vector<int32_t> meta(NB,0); // low 8 bits order, high 24 bits min(total,0xffffff)
 long long total_matched=0; double sum_match_len=0;
 for(int L: orders){
  if(L>=T) continue;
  // compute qhash for positions i where i>=L (target index i)
  unordered_map<uint64_t,int> mp; mp.reserve(B*(T-L)+10);
  vector<int> qid(NB,-1);
  (void)pow257;
  for(int b=0;b<B;b++){
   uint64_t h=0; const uint8_t* s=&calib[b*T];
   for(int i=0;i<L;i++) h=h*257ULL + s[i];
   // current h is hash of s[0..L-1] corresponds target i=L (context s[0..L-1])
   for(int i=L;i<T;i++){
    auto it=mp.find(h);
    int id;
    if(it==mp.end()){ id=(int)mp.size(); mp.emplace(h,id); } else id=it->second;
    qid[b*T+i]=id;
    if(i+1<T) h=(h - (uint64_t)s[i-L]*pow257[L-1])*257ULL + (uint64_t)s[i];
   }
  }
  int nk=(int)mp.size(); if(nk==0) continue;
  // bloom bitset
  const uint32_t BM=(1u<<22); // 4M bits = 512KB
  vector<uint64_t> bloom((BM+63)/64,0);
  auto bh=[&](uint64_t x){ return (uint32_t)((x ^ (x>>33) ^ (x>>17))*0x9E3779B97F4A7C15ULL & (BM-1)); };
  for(auto &kv: mp){ uint32_t x=bh(kv.first); bloom[x>>6] |= (1ULL<<(x&63)); }
  vector<uint32_t> counts((size_t)nk*256,0);
  // scan corpus for context of length L ending at pos-1, next byte corpus[pos]
  long long limit=clen-holdout;
  if(limit<=L) continue;
  uint64_t h=0; for(int i=0;i<L;i++) h=h*257ULL + corpus[i];
  for(long long pos=L; pos<limit; pos++){
   // check not overlap excluded [ex_lo,ex_hi)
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
  // fill calib positions not yet filled with total>0
  double beta=0.25;
  for(int b=0;b<B;b++){
   for(int i=L;i<T;i++){
    int id=qid[b*T+i]; if(id<0) continue;
    uint32_t* cnt=&counts[(size_t)id*256];
    uint32_t tot=0; for(int k=0;k<256;k++) tot+=cnt[k];
    if(tot==0) continue;
    uint64_t cum[257]; cum[0]=0; for(int k=0;k<256;k++) cum[k+1]=cum[k]+cnt[k];
    int y=calib[b*T+i];
    int prefix=0;
    bool already = meta[b*T+i]!=0;
    if(already) continue;
    int wrote=0;
    for(int bit=0;bit<8;bit++){
     int width=1<<(8-bit); int lo=prefix*width; int mid=lo+(width>>1); int hi=lo+width;
     double m0=(double)(cum[mid]-cum[lo]), m1=(double)(cum[hi]-cum[mid]);
     double p1=(m1+beta)/(m0+m1+2.0*beta);
     if(p1<1e-7)p1=1e-7; if(p1>1-1e-7)p1=1-1e-7;
     double full=log(p1/(1-p1)); if(full<-8)full=-8; if(full>8)full=8;
     out[(size_t)(b*T+i)*8+bit]=(float)full;
     prefix=(prefix<<1)|((y>>(7-bit))&1);
    }
    uint32_t cval = tot>0xffffff?0xffffff:tot;
    meta[b*T+i]=(int32_t)((L<<24)|cval);
    total_matched++; sum_match_len+=L;
   }
  }
  fprintf(stderr,"order %d keys %d matched_so_far %lld\n",L,nk,total_matched);
 }
 {ofstream fo(out_bits,ios::binary); fo.write((char*)out.data(),out.size()*sizeof(float));}
 {ofstream fm(out_meta,ios::binary); fm.write((char*)meta.data(),meta.size()*sizeof(int32_t));}
 fprintf(stderr,"DONE matched=%lld avg_order=%.2f\n",total_matched,total_matched?sum_match_len/total_matched:0);
 return 0;
}
