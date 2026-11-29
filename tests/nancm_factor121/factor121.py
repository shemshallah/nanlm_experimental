"""Frozen v119/v120 factorization: source energy versus admission.
No training, no parameter mutation, no coefficient selection on DEV.
Replay canonical responses before interpreting any ablation.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,load_data
from field118 import Chat118
from field119 import Chat119
from field120 import Chat120
from train115 import digest
from train118 import recover_pairs
from train119 import evaluate,human_eval,natural
from train120 import swapped_pairs

class Factor121(Chat120):
    source121=1.
    admit121=1.
    def start120(self,anchor,path,ids,valid,keys,mask,q,lex=None):
        if self.source121==self.admit121==1.:
            return super().start120(anchor,path,ids,valid,keys,mask,q,lex)
        mass=path.sum(-1,keepdim=True)
        original=path/mass.clamp_min(1e-30)
        if self.source121:
            delta=8.*self.read120(self.features120(keys,ids,valid,mask,lex)).squeeze(-1).tanh()
            logpath=path.clamp_min(1e-30).log().masked_fill(~valid,-torch.inf)
            logaddr=F.log_softmax(logpath+delta,-1)
            posterior=logaddr.exp()
        else:
            delta=torch.zeros_like(path)
            posterior=original
            logaddr=posterior.clamp_min(1e-30).log().masked_fill(~valid,-torch.inf)
        oldlogit=self.entry119(self.entry_features119(anchor,path,ids,q))
        if self.admit121:
            question=(keys*mask[...,None]).sum(1)/mask.sum(-1,keepdim=True).clamp_min(1)
            f=torch.cat((self.entry_features119(anchor,posterior*mass,ids,q),question,oldlogit,
                         posterior.amax(-1,keepdim=True)),-1)
            logit=oldlogit+8.*self.admit120(f).tanh()
        else:logit=oldlogit
        prior=self.scale119*.995*logit.sigmoid()*(mass>0)
        latent=torch.cat((prior*posterior,torch.zeros_like(prior)),-1).double()
        return latent,logaddr,logit,delta

@torch.no_grad()
def entry_stats(net,pairs):
    vals=[];ranks=[];margins=[];both=[]
    for a,b in pairs:
        good=[]
        for r,o in ((a,b),(b,a)):
            state,anchor,q=net.prefill(r[0]);path=state[1][0,:-1]
            pos=r[0].find(r[1][:-1]);neg=r[0].find(o[1][:-1])
            assert pos>=0 and neg>=0
            vals.append(float(path.sum()))
            ranks.append(int((path>path[pos]).sum())+1)
            margins.append(float((path[pos].clamp_min(1e-30).log()-path[neg].clamp_min(1e-30).log())/math.log(2)))
            good.append(bool(path[pos]>path[neg]))
        both.append(all(good))
    return dict(mean_entry=float(np.mean(vals)),address_top1=sum(r==1 for r in ranks),
        address_top5=sum(r<=5 for r in ranks),both_address_preferences=sum(both),
        mean_address_margin_bits=float(np.mean(margins)))

def main():
    ap=argparse.ArgumentParser()
    for k in ('v119','v119-metrics','v120','v120-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    hashes={k:digest(getattr(a,k)) for k in ('v119','v120')}
    c119=torch.load(a.v119,map_location='cpu',weights_only=True)
    c120=torch.load(a.v120,map_location='cpu',weights_only=True)
    m119=json.loads(a.v119_metrics.read_text());m120=json.loads(a.v120_metrics.read_text())
    assert m119['report_stage']==m120['report_stage']=='final'
    assert c120['parent_sha256']==m120['parent_sha256']==hashes['v119']
    assert c119['data_sha256']==c120['data_sha256']
    old=Chat119().eval().requires_grad_(False);old.scale119=1.;old.load_state_dict(c119['chat119'])
    model=Factor121().eval().requires_grad_(False);model.load_state_dict(c120['chat120'])
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in old.state_dict().items())
    panels={k:recover_pairs(v['final']) for k,v in m120['reports'].items()}
    # This is an explicit value swap of an existing held-out template panel,
    # not an independently collected natural dialogue benchmark.
    panels['explicit_value_swap']=swapped_pairs(panels['fresh_swap120'])
    _,dev,manifest=load_data(a.data);assert manifest['sha256']==c120['data_sha256']
    humans={'matched':natural(dev,11922,64),'fresh':natural(dev,12022,64)}
    arms=[('v119',0,0,0),('v120',1,1,1),('admission_only',1,0,1),('source_only',1,1,0)]
    reports={}
    for name,scale,source,admit in arms:
        model.scale120=scale;model.source121=source;model.admit121=admit
        memory={}
        for label,pairs in panels.items():
            report=evaluate(model,pairs)
            if label!='explicit_value_swap' and name in ('v119','v120'):
                expect=m120['reports'][label]['baseline' if name=='v119' else 'final']
                assert [r['response_hex'] for r in report['responses']]==[r['response_hex'] for r in expect['responses']],(name,label)
            report['source']=entry_stats(model,pairs)
            report['wrong_alternative']=sum(r['response']==r['alternative'] and r['eot'] for r in report['responses'])
            memory[label]=report
            print('FACTOR121_PANEL '+json.dumps(dict(arm=name,panel=label,summary=report['overall'],source=report['source'],wrong=report['wrong_alternative']),allow_nan=False),flush=True)
        human={}
        for label,rows in humans.items():
            report=human_eval(model,rows)
            with torch.no_grad():
                report['mean_entry']=float(np.mean([model.prefill(r[0])[0][1].sum().item() for r in rows]))
            if name in ('v119','v120'):
                expected=m120['natural'][label]['baseline' if name=='v119' else 'final']
                assert abs(report['bpb']-expected['bpb'])<1e-6
            human[label]=report
            print('FACTOR121_HUMAN '+json.dumps(dict(arm=name,panel=label,bpb=report['bpb'],mean_entry=report['mean_entry']),allow_nan=False),flush=True)
        orig=memory['fresh_swap120']['responses'];swap=memory['explicit_value_swap']['responses']
        equiv=sum(r['exact'] and s['exact'] for r,s in zip(orig,swap))
        total=sum(memory[k]['overall']['exact'] for k in m119['reports'])
        summary=dict(arm=name,matched_exact=total,matched_n=448,swap_both_exact=equiv,
                     human_matched_bpb=human['matched']['bpb'],human_fresh_bpb=human['fresh']['bpb'])
        reports[name]=dict(memory=memory,human=human,summary=summary)
        print('FACTOR121_ARM '+json.dumps(summary,allow_nan=False),flush=True)
    assert all(digest(getattr(a,k))==v for k,v in hashes.items())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(report_stage='final',checkpoint_hashes=hashes,arms=reports,
        scope='frozen reused panels and explicit held-out value swaps; no trained checkpoint or production promotion'),indent=2,allow_nan=False))
    print('FACTOR121_FINAL '+json.dumps({k:v['summary'] for k,v in reports.items()}),flush=True)
if __name__=='__main__':main()
