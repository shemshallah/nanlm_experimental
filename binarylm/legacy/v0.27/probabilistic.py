"""Native next-bit sampling: no greedy, temperature, token constraints or postprocessing.
All byte/word interpretations are offline evaluation only. Reproducible CPU random draws.
"""
import argparse,json,math,re
from pathlib import Path
import numpy as np,torch
from field import Field
from slow_field import SlowField


def load_field(path):
    ck=torch.load(path,weights_only=True)
    f=SlowField(torch.load(Path(__file__).with_name('linked.pt'),weights_only=True)) if ck.get('registers',0) else Field()
    f.restore(ck);return f.eval()


def logits(f,h):
    return f.state_logits(h) if isinstance(f,SlowField) else f.readout(h[0])

@torch.no_grad()
def generate_bits(f,prompt,steps,seed=0,samples=1):
    """prompt is a [batch,time] binary tensor; independent Bernoulli per lane per step."""
    if steps<1 or samples<1 or prompt.ndim!=2 or prompt.shape[1]==0 or not ((prompt==0)|(prompt==1)).all():raise ValueError('nonempty binary prompt required')
    _,h=f(prompt.float()*2-1);h=h.repeat_interleave(samples,dim=1)
    rng=torch.Generator(device='cpu').manual_seed(seed);out=[]
    for _ in range(steps):
        p=torch.sigmoid(logits(f,h));b=(torch.rand(p.shape,generator=rng)<p).float();out.append(b[:,0].to(torch.uint8));_,h=f(b*2-1,h)
    return torch.stack(out,dim=1)

@torch.no_grad()
def evaluate(f,raw,seed=21021,n=512,samples=8):
    rng=np.random.default_rng(seed);bb=np.unpackbits(np.frombuffer(raw,dtype=np.uint8));words=[m for m in re.finditer(rb'(?<![A-Za-z])[A-Za-z]{2,12} ',raw) if m.start()>=32];ws=[words[i] for i in rng.choice(len(words),n,replace=False)];ctx=torch.tensor(np.stack([bb[8*m.start()-256:8*m.start()] for m in ws]));target=[m.group() for m in ws];t=torch.tensor(np.stack([np.pad(np.unpackbits(np.frombuffer(w,dtype=np.uint8)),(0,104-8*len(w))) for w in target])).float();mask=torch.arange(104)[None,:]<torch.tensor([8*len(w) for w in target])[:,None];_,h=f(ctx.float()*2-1);z,_=f(t[:,:-1]*2-1,h);z=torch.cat([logits(f,h),z],1);ll=-(torch.nn.functional.binary_cross_entropy_with_logits(z,t,reduction='none')*mask).sum(1);prob=ll.double().exp().numpy();hit=[];valid=[];space=[]
    # Samples are evaluated, not selected; an exact hit includes the target terminating space.
    for j in range(0,n,64):
        pred=np.packbits(generate_bits(f,ctx[j:j+64],104,seed+j,samples).numpy(),axis=1).reshape(-1,samples,13)
        for k,row in enumerate(pred):
            hit.append([bytes(x).startswith(target[j+k]) for x in row]);valid.append([bool(re.match(rb'[A-Za-z]+ ',bytes(x))) for x in row]);space.append([32 in x for x in row]);
    hit=np.array(hit);valid=np.array(valid);space=np.array(space);out={'bits':f.bits,'n':n,'samples_per_context':samples,'sampling_seed':seed,'exact_word_probability':float(prob.mean()),'word_bpb':float(-ll.sum()/mask.sum()/math.log(2)*8),'sample_exact_rate':float(hit.mean()),'sample_exact_count':int(hit.sum()),'sample_any_exact_rate':float(hit.any(1).mean()),'sample_any_exact_count':int(hit.any(1).sum()),'sample_expected_any_exact_rate':float((1-(1-prob)**samples).mean()),'sample_wordlike_rate':float(valid.mean()),'sample_space_rate':float(space.mean()),'lengths':{},'generation':{}}
    for lo,hi in [(2,3),(4,5),(6,8),(9,12)]:
        idx=np.array([lo<=len(w)-1<=hi for w in target]);out['lengths'][f'{lo}-{hi}']={'n':int(idx.sum()),'mean_exact_probability':float(prob[idx].mean()),'exact_samples':int(hit[idx].sum()),'exact_sample_rate':float(hit[idx].mean())}
    for j,prompt in enumerate([b'The little bird ',b'What is a tree? ',b'The law states that ',b'Hello, how are you? ']):
        c=torch.tensor(np.unpackbits(np.frombuffer(prompt,dtype=np.uint8))[None,:]);v=np.packbits(generate_bits(f,c,512,seed+10000+j,8).numpy(),axis=1);texts=[bytes(x).decode('ascii','backslashreplace') for x in v];printable=((v>=32)&(v<=126))|np.isin(v,[9,10,13]);reps=[]
        for x in v:
            grams=[bytes(x[k:k+4]) for k in range(len(x)-3)];reps.append(1-len(set(grams))/len(grams))
        out['generation'][prompt.decode()]={'samples':texts,'raw_hex':[bytes(x).hex() for x in v],'printable_rate':float(printable.mean()),'repeated_4gram_fraction':float(np.mean(reps))}
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint');ap.add_argument('out');ap.add_argument('--seed',type=int,default=21021);ap.add_argument('--samples',type=int,default=8);ap.add_argument('--corpus',default='new_test.txt');a=ap.parse_args();torch.set_num_threads(1);r=evaluate(load_field(a.checkpoint),Path(a.corpus).read_bytes(),a.seed,samples=a.samples);Path(a.out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k not in ('generation','lengths')},flush=True)
