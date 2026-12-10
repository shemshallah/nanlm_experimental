"""Transport prequential context counts from adjacent-transition coordinates."""
import numpy as np
import torch
from train295 import stats

def context_stats(arr, mode='literal'):
    if mode=='literal':return stats(arr,'joint_literal')
    arr=np.asarray(arr,dtype=np.int64)
    prev=np.concatenate((np.zeros((arr.shape[0],1),np.int64),arr[:,:-1]),1)
    counts=stats(arr^prev,'joint_literal')
    counts=torch.where(torch.as_tensor(prev,dtype=torch.bool)[...,None,None],counts.flip(-1),counts)
    if mode=='relative':return counts
    if mode=='joint':return torch.cat((stats(arr,'joint_literal'),counts),-2)
    raise ValueError(mode)
