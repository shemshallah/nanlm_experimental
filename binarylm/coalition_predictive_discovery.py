"""Exact coalition and interaction discovery for residual experts.

Diagnostic only: target-dependent values are descriptive outcomes, never fed
into a predictor. This tests whether combinations contain stable non-additive
predictive value before training a larger substrate.
"""
from __future__ import annotations
import math
import numpy as np

def _lag1(x):
    x=np.asarray(x,dtype=np.float64)
    if len(x)<2 or np.std(x)==0: return 0.0
    x=x-np.mean(x)
    return float(np.dot(x[:-1],x[1:])/max(1e-30,np.dot(x,x)))

def coalition_discovery(built:dict,*,specialist_indices=None,window_events:int=4096,
                        shuffle_replicates:int=128,shuffle_seed:int=90125)->dict:
    """Enumerate coalition outcomes and temporal interaction diagnostics."""
    P=np.asarray(built["masked_P"],dtype=np.float64)
    bits=np.asarray(built["masked_bits"],dtype=np.float64)
    names=list(built["expert_names"])
    n,T=int(built["masked_events"]),int(built["T"])
    if P.ndim!=2 or P.shape[1]!=n or len(bits)!=n: raise ValueError("inconsistent masked arrays")
    if P.shape[0]!=len(names): raise ValueError("expert names do not match prediction rows")
    if not np.all(np.isfinite(P)) or np.any((P<=0)|(P>=1)): raise ValueError("predictions must be in (0,1)")
    if np.any((bits!=0)&(bits!=1)): raise ValueError("targets must be binary")
    if specialist_indices is None: specialist_indices=list(range(1,len(names)))
    specialist_indices=[int(i) for i in specialist_indices]
    if len(specialist_indices)>8 or len(set(specialist_indices))!=len(specialist_indices):
        raise ValueError("use at most eight unique specialists")
    if any(i<=0 or i>=len(names) for i in specialist_indices): raise ValueError("invalid specialist index")
    if window_events<1 or shuffle_replicates<0: raise ValueError("invalid window size or shuffle count")
    m=len(specialist_indices); masks=list(range(1<<m))
    losses=np.empty((len(masks),n),dtype=np.float64); coalition_names={}
    for mask in masks:
        selected=[0]+[specialist_indices[j] for j in range(m) if mask&(1<<j)]
        p=np.clip(np.mean(P[selected],axis=0),1e-15,1-1e-15)
        losses[mask]=-np.log2(np.where(bits>.5,p,1-p))
        coalition_names[str(mask)]=[names[i] for i in selected[1:]]
    gain=losses[0][None,:]-losses
    mean_gain=np.mean(gain,axis=1) if n else np.zeros(len(masks))
    # Möbius transform isolates each interaction order, including 3-way terms.
    mobius={}
    for mask in masks:
        value=mean_gain[mask]; sub=mask
        while sub:
            sub=(sub-1)&mask; value-=mobius[sub]
        mobius[mask]=float(value)
    shapley=np.zeros(m,dtype=np.float64)
    for j in range(m):
        for mask in masks:
            if mask&(1<<j): continue
            s=mask.bit_count()
            weight=math.factorial(s)*math.factorial(m-s-1)/math.factorial(m)
            shapley[j]+=weight*(mean_gain[mask|(1<<j)]-mean_gain[mask])
    pair={}
    for a in range(m):
        for b in range(a+1,m):
            pair[f"{names[specialist_indices[a]]}__{names[specialist_indices[b]]}"]=mobius[(1<<a)|(1<<b)]
    full=(1<<m)-1; windows=[]
    for start in range(0,n,window_events):
        stop=min(n,start+window_events); local=np.mean(gain[:,start:stop],axis=1)
        windows.append({"start_event":start,"stop_event":stop,"events":stop-start,
          "coalition_gain_bpb_on_masked":{str(k):float(local[k]) for k in masks},
          "full_coalition_gain_bpb":float(local[full])})
    synergy=gain[full]-np.sum([gain[1<<j] for j in range(m)],axis=0)
    observed_ac1=_lag1(synergy); null=[]
    if shuffle_replicates and n>1:
        rng=np.random.default_rng(int(shuffle_seed))
        null=np.asarray([_lag1(synergy[rng.permutation(n)]) for _ in range(shuffle_replicates)])
    else: null=np.asarray([],dtype=np.float64)
    if len(null):
        exceed=int(np.count_nonzero(np.abs(null)>=abs(observed_ac1)))
        null_summary={"replicates":int(len(null)),"mean":float(np.mean(null)),
          "std":float(np.std(null)),"q025":float(np.quantile(null,.025)),
          "q975":float(np.quantile(null,.975)),
          "two_sided_empirical_p":float((exceed+1)/(len(null)+1)),"seed":int(shuffle_seed)}
    else: null_summary={"replicates":0}
    wg=np.asarray([w["full_coalition_gain_bpb"] for w in windows])
    window_summary={"count":int(len(windows)),
      "positive_full_coalition_windows":int(np.count_nonzero(wg>0)),
      "negative_full_coalition_windows":int(np.count_nonzero(wg<0)),
      "mean":float(np.mean(wg)) if len(wg) else 0.0,
      "std":float(np.std(wg)) if len(wg) else 0.0,
      "min":float(np.min(wg)) if len(wg) else 0.0,
      "max":float(np.max(wg)) if len(wg) else 0.0}
    return {"format":"nan-coalition-predictive-discovery-v2",
      "interpretation":"descriptive hindsight coalition diagnostics; not a deployable predictor",
      "expert_names":names,"specialist_names":[names[i] for i in specialist_indices],
      "coalition_names":coalition_names,"masked_events":n,"stream_bytes":T,
      "window_events":int(window_events),
      "coalition_gain_bpb_on_masked":{str(k):float(mean_gain[k]) for k in masks},
      "coalition_gain_bpb_full_stream":{str(k):float(mean_gain[k]*n/max(1,T)) for k in masks},
      "shapley_gain_bpb_on_masked":{names[specialist_indices[j]]:float(shapley[j]) for j in range(m)},
      "mobius_interaction_gain_bpb_on_masked":{str(k):float(mobius[k]) for k in masks},
      "pair_interaction_gain_bpb_on_masked":pair,
      "full_coalition_gain_bpb_on_masked":float(mean_gain[full]),
      "full_coalition_additive_singleton_gain_bpb":float(sum(mean_gain[1<<j] for j in range(m))),
      "full_coalition_nonadditive_interaction_bpb":float(mean_gain[full]-sum(mean_gain[1<<j] for j in range(m))),
      "full_synergy_lag1_autocorrelation":observed_ac1,"full_synergy_shuffle_null":null_summary,
      "window_summary":window_summary,"window_results":windows,
      "scoring_note":"masked-event gains scale to full-stream BPB with all bits in denominator",
      "pooling_note":"equal-weight arithmetic probability pooling; hindsight only"}
