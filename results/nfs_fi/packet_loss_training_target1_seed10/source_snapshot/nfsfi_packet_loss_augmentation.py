"""Deterministic per-sample/epoch packet deletion, shared between architectures."""
import collections
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import Dataset
from evaluate_nfsfi_packet_loss import keep_indices,retained_deltas


class AugmentedSamples(Dataset):
    def __init__(self,dataset,seed,stream):
        self.dataset=dataset;self.seed=seed;self.stream=stream
        self.set_epoch(0,'unstarted')
    def __len__(self):return len(self.dataset)
    def set_epoch(self,epoch,phase):
        self.epoch=epoch;self.phase=phase;self.digest=hashlib.sha256()
        self.counts=collections.Counter();self.original_packets=0;self.retained_packets=0
    def __getitem__(self,i):
        x,dt,n,y=self.dataset[i]
        sample_id=self.dataset.records[i]['id']
        key=f'{self.seed}:{self.stream}:{self.phase}:{self.epoch}:{sample_id}'
        seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
        rng=np.random.default_rng(seed)
        rate=float(rng.choice([0.,.2,.5,.7]));pattern='iid' if rng.integers(2)==0 else 'block'
        indices=keep_indices(n,pattern,rate,seed,sample_id)
        signals=torch.full_like(x,-1);deltas=torch.zeros_like(dt)
        signals[:len(indices)]=x[indices]
        deltas[:len(indices)]=torch.from_numpy(retained_deltas(dt[:n].numpy(),indices))
        self.digest.update(key.encode());self.digest.update(indices.astype('<i4').tobytes())
        self.counts[f'{pattern}_{rate}']+=1
        self.original_packets+=n;self.retained_packets+=len(indices)
        return signals,deltas,len(indices),y
    def audit(self):
        return dict(mask_sha256=self.digest.hexdigest(),counts=dict(sorted(self.counts.items())),
            original_packets=self.original_packets,retained_packets=self.retained_packets)
