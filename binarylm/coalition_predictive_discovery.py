"""Exact coalition and interaction discovery for residual experts.

Diagnostic only: target-dependent values are descriptive outcomes, never fed
into a predictor. This tests whether combinations contain stable non-additive
predictive value before training a larger substrate.
"""
from __future__ import annotations
import math
import numpy as np

def coalition_discovery(built: dict, *, specialist_indices=None, window_events: int = 4096) -> dict:
    P = np.asarray(built["masked_P"], dtype=np.float64)
    bits = np.asarray(built["masked_bits"], dtype=np.float64)
    names = list(built["expert_names"])
    n, T = int(built["masked_events"]), int(built["T"])
    if P.ndim != 2 or P.shape[1] != n or len(bits) != n:
        raise ValueError("inconsistent masked prediction arrays")
    if not np.all(np.isfinite(P)) or np.any((P <= 0) | (P >= 1)):
        raise ValueError("predictions must be finite probabilities in (0,1)")
    if specialist_indices is None:
        specialist_indices = list(range(1, len(names)))
    specialist_indices = [int(i) for i in specialist_indices]
    if len(specialist_indices) > 8 or len(set(specialist_indices)) != len(specialist_indices):
        raise ValueError("use at most eight unique specialists")
    if any(i <= 0 or i >= len(names) for i in specialist_indices) or window_events < 1:
        raise ValueError("invalid specialist index or window size")
    m = len(specialist_indices)
    masks = list(range(1 << m))
    losses = np.empty((len(masks), n), dtype=np.float64)
    coalition_names = {}
    for mask in masks:
        selected = [0] + [specialist_indices[j] for j in range(m) if mask & (1 << j)]
        p = np.clip(np.mean(P[selected], axis=0), 1e-15, 1-1e-15)
        losses[mask] = -np.log2(np.where(bits > .5, p, 1-p))
        coalition_names[str(mask)] = [names[i] for i in selected[1:]]
    gain = losses[0][None, :] - losses
    mean_gain = np.mean(gain, axis=1) if n else np.zeros(len(masks))
    shapley = np.zeros(m, dtype=np.float64)
    for j in range(m):
        for mask in masks:
            if mask & (1 << j): continue
            s = mask.bit_count()
            weight = math.factorial(s)*math.factorial(m-s-1)/math.factorial(m)
            shapley[j] += weight*(mean_gain[mask | (1 << j)]-mean_gain[mask])
    pair = {}
    for a in range(m):
        for b in range(a+1,m):
            vals=[]
            for mask in masks:
                if mask & (1<<a) or mask & (1<<b): continue
                vals.append(mean_gain[mask|(1<<a)|(1<<b)]-mean_gain[mask|(1<<a)]-mean_gain[mask|(1<<b)]+mean_gain[mask])
            pair[f"{names[specialist_indices[a]]}__{names[specialist_indices[b]]}"]=float(np.mean(vals))
    windows=[]
    for start in range(0,n,window_events):
        stop=min(n,start+window_events)
        local=np.mean(gain[:,start:stop],axis=1)
        windows.append({"start_event":start,"stop_event":stop,"events":stop-start,
                       "coalition_gain_bpb_on_masked":{str(k):float(local[k]) for k in masks}})
    full=(1<<m)-1
    synergy=gain[full]-np.sum([gain[1<<j] for j in range(m)],axis=0)
    if len(synergy)>1 and np.std(synergy)>0:
        x=synergy-np.mean(synergy)
        ac1=float(np.dot(x[:-1],x[1:])/max(1e-30,np.dot(x,x)))
    else: ac1=0.0
    return {
      "format":"nan-coalition-predictive-discovery-v1",
      "interpretation":"descriptive hindsight coalition diagnostics; not a deployable predictor",
      "expert_names":names,"specialist_names":[names[i] for i in specialist_indices],
      "coalition_names":coalition_names,"masked_events":n,"stream_bytes":T,
      "window_events":int(window_events),
      "coalition_gain_bpb_on_masked":{str(k):float(mean_gain[k]) for k in masks},
      "coalition_gain_bpb_full_stream":{str(k):float(mean_gain[k]*n/max(1,T)) for k in masks},
      "shapley_gain_bpb_on_masked":{names[specialist_indices[j]]:float(shapley[j]) for j in range(m)},
      "pair_interaction_gain_bpb_on_masked":pair,
      "full_coalition_gain_bpb_on_masked":float(mean_gain[full]),
      "full_coalition_additive_singleton_gain_bpb":float(sum(mean_gain[1<<j] for j in range(m))),
      "full_coalition_nonadditive_interaction_bpb":float(mean_gain[full]-sum(mean_gain[1<<j] for j in range(m))),
      "full_synergy_lag1_autocorrelation":ac1,"window_results":windows,
      "scoring_note":"masked-event gains are scaled to full-stream BPB using the same evidence mask; every bit remains in the denominator"
    }
