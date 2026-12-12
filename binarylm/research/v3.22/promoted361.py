"""Promoted CPU architecture v3.61, with verified trained artifacts.
Default: 50M recovery (best generation/legacy compromise);
50M control is the clean WikiText record holder.
"""
import numpy as np
import torch
from consolidated353 import ConsolidatedField
from multi361 import MultiTransfer
from evaluate361 import EXPECTED,LEGACY_TRAIN
from evaluate358 import TRAIN,LENGTH,evidence_hash
from evaluate349 import load_interface
from train343 import PARENT
from continue339 import fingerprint

VERSION="3.61"
PRIMES={
 (50,"control"):("4fafde08cfd97c4c9e3ea50e17f7ab4d10030591171ec817cc80a7b4213c9ae7","d3f1d8bf6ee0fea3be7c55bb18bb97950fc8eb3cfc874ba884032d07f9bb774f","0c6661cb12fd89c44b962257a73327c6b00c2e56a017097536ebd1d747697251"),
 (50,"recovery"):("01458186d65498ba1b11fe5fe5dbd2beddacb34b9cb9add425866f111f1d27e3","7e9ae93a183c1678ae26ae673cbcc05028c82f844e6340bc1472a1cd973027ff","6934384ab5f5ff7b1f360580878fd1bd4247e1bb1d6bfd41d088ca3bebe06dd8"),
 (128,"control"):("72d203bd22d1d174a4c311e40422af5e6f30532a6d2c4fe832137a2c0fa0ee48","98b6fb0547ac1f1ff7e9095c8db280becfc62acfb45e58161f100f3b1d258140","4876ba923a00d41af6460201756c9dc69807fb520df15b651f67bd6c1b24b680"),
 (128,"recovery"):("9df70e804090d0bb185df95b1e79ef0ff1495aa988dec9ab47ef9fcee4813411","3c0345eee534c1e2345b2fd801075f0da36f9b5e904471cb3d5e8db5c2056a71","dd9e07f27390a7914e5b6e245e53a1c3795e2641b6f9b492a99a3cea68a6f23a")}
def unpack(v):
    if isinstance(v,dict) and set(v)=={"array"}:return v["array"].numpy().copy()
    if isinstance(v,tuple):return tuple(unpack(q) for q in v)
    return v
def load(parent_path,residual,posterior,prime_path,scale=50,lineage="recovery"):
    parent=ConsolidatedField(scale)
    payload=torch.load(parent_path,map_location="cpu",weights_only=True)
    pm=payload["metadata"]
    assert pm["scale"]==scale and pm["version"]=="3.56" and pm["mode"]==lineage and pm["train_sha256"]==TRAIN
    parent.residual.trunk.load_state_dict(payload["weights"],strict=True);del payload
    original=fingerprint(parent.residual.trunk.state_dict());assert original==EXPECTED[scale][lineage]
    hashes={mode:load_interface(getattr(parent,mode),path,scale,mode,PARENT[scale],LEGACY_TRAIN)
            for mode,path in (("residual",residual),("posterior",posterior))}
    parent.sync_interfaces();parent.eval()
    q=torch.load(prime_path,map_location="cpu",weights_only=True)
    assert q["scale"]==scale and q["lineage"]==lineage and q["parent_sha256"]==original
    assert q["interface_hashes"]==hashes and q["source_sha256"]==(TRAIN,TRAIN,LEGACY_TRAIN)
    assert q["offsets"]==(16000000,32000000,6800000) and q["source_bits"]==LENGTH
    primes=unpack(q["primes"])
    assert tuple(evidence_hash(p) for p in primes)==tuple(q["hashes"])==PRIMES[scale,lineage]
    model=MultiTransfer(parent,primes);model.eval();model.mode="contextual5"
    return model
