"""AKV operation identities and copy-on-write KV gather/reposition.

Retained values and contextual K states are never recomputed. The inverse/forward
RoPE transform follows AKV's context_reposition kernel, with a portable PyTorch
implementation for the Transformers reference backend. Same-position copies
preserve source bits. Native SGLang scheduling is deliberately not modified here.
"""
from __future__ import annotations
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
import torch
from transformers import DynamicCache
from ..sglang.srt.context_system.ir import ContextKeyData

class CacheGone(ValueError):
    pass

@dataclass
class Snapshot:
    cache: Any
    positions: tuple[int, ...]

    @property
    def bytes(self):
        return sum(t.numel()*t.element_size() for layer in self.cache.layers
                   if layer.is_initialized for t in (layer.keys,layer.values))

class OperationRadix:
    """Prefix index using AKV's structured record matcher, never token-only keys.

    The initial reference implementation scans a bounded set of leaf snapshots.
    It preserves AKV's virtual-event/real-token identity without claiming the
    production radix tree's lookup complexity or allocator integration.
    """
    def __init__(self, capacity=128):
        self.entries=OrderedDict()
        self.capacity=capacity
    def find(self, key):
        for version, candidate in reversed(self.entries.items()):
            if len(candidate.token_to_record)==len(key.token_to_record) and candidate.match(key,0,0,len(key.token_to_record))==len(key.token_to_record):
                return version
        return None
    def insert(self, version, key):
        self.entries[version]=key
        while len(self.entries)>self.capacity:
            self.entries.popitem(last=False)
    def remove(self, version):
        self.entries.pop(version,None)

class KVMaterializer:
    def __init__(self, model):
        self.model=model
        config=model.config
        if config.model_type not in ('qwen3','qwen2'):
            raise ValueError('Initial AKV branch backend supports Qwen2/Qwen3 full-attention models only')
        rope=getattr(config,'rope_parameters',None) or getattr(config,'rope_scaling',None) or {}
        if isinstance(rope,dict) and rope.get('rope_type',rope.get('type','default'))!='default':
            raise ValueError('Dynamic/scaled RoPE is not supported by this branch backend')
        if getattr(config,'use_sliding_window',False) or any('sliding' in x for x in (getattr(config,'layer_types',None) or [])):
            raise ValueError('Sliding-window cache edits are not supported')
        self.rotary=model.model.rotary_emb
    def empty(self):
        return Snapshot(DynamicCache(config=self.model.config),())
    def key(self, ids, operations):
        return ContextKeyData.from_branch(list(ids),list(range(len(ids))),operations)
    def _rope(self, positions, reference):
        pos=torch.tensor([positions],device=reference.device,dtype=torch.long)
        cos,sin=self.rotary(reference,pos)
        return cos[0].float()[None,None,:,:],sin[0].float()[None,None,:,:]
    @torch.inference_mode()
    def reposition(self, keys, old, new):
        if tuple(old)==tuple(new):
            return keys.clone()
        old_cos,old_sin=self._rope(old,keys)
        new_cos,new_sin=self._rope(new,keys)
        values=keys.float()
        half=values.shape[-1]//2
        x,y=values[...,:half],values[...,half:]
        c,s=old_cos[...,:half],old_sin[...,:half]
        denom=c.square()+s.square()
        first=(x*c+y*s)/denom
        second=(y*c-x*s)/denom
        nc,ns=new_cos[...,:half],new_sin[...,:half]
        result=torch.cat((first*nc-second*ns,second*nc+first*ns),-1).to(keys.dtype)
        same=torch.tensor([a==b for a,b in zip(old,new)],device=keys.device)[None,None,:,None]
        return torch.where(same,keys,result)
    @torch.inference_mode()
    def gather(self, pieces):
        """pieces: (immutable source snapshot, physical start, end) in target order."""
        pieces=list(pieces)
        if not pieces:return self.empty(),0
        result=self.empty();offset=0;moved=0
        for source,start,end in pieces:
            if not 0<=start<end<=len(source.positions):raise ValueError('Invalid source KV span')
        for layer_index,layer in enumerate(result.cache.layers):
            keys=[];values=[];offset=0
            for source,start,end in pieces:
                old=source.positions[start:end];new=tuple(range(offset,offset+end-start))
                source_layer=source.cache.layers[layer_index]
                keys.append(self.reposition(source_layer.keys[...,start:end,:],old,new))
                values.append(source_layer.values[...,start:end,:])
                offset+=end-start
            # Each destination owns K and V storage; gathering never edits sources.
            layer.keys=torch.cat(keys,-2).contiguous()
            layer.values=torch.cat(values,-2).clone().contiguous()
            layer.is_initialized=True
            layer.device=layer.keys.device
        offset=0
        for source,start,end in pieces:
            moved+=sum(a!=b for a,b in zip(source.positions[start:end],range(offset,offset+end-start)))
            offset+=end-start
        result.positions=tuple(range(offset))
        return result,moved
    @torch.inference_mode()
    def extend(self,snapshot,ids):
        if not ids:return None
        start=len(snapshot.positions)
        if snapshot.cache.get_seq_length()!=start:raise RuntimeError("KV storage and logical positions disagree")
        inputs=torch.tensor([ids],device=self.model.device,dtype=torch.long)
        positions=torch.arange(start,start+len(ids),device=self.model.device)[None,:]
        output=self.model(input_ids=inputs,position_ids=positions,cache=snapshot.cache,
                          attention_mask=torch.ones((1,start+len(ids)),device=self.model.device,dtype=torch.long),use_cache=True)
        snapshot.positions+=tuple(range(start,start+len(ids)))
        if snapshot.cache.get_seq_length()!=len(snapshot.positions):raise RuntimeError("Model did not append to the expected KV cache")
        return output.logits[0,-1].float()
