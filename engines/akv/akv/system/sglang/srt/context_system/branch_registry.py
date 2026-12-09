"""Native scheduler-owned immutable KV branches.

All pages belong to the native allocator/radix tree. A version owns a radix
lease, not a separate tensor cache. Destination namespaces are SHA-256 operation
identities; ordinary token prefixes cannot alias them. This module is independent
of model execution and accepts narrow native interfaces for fault-injection tests.
"""
from __future__ import annotations
import hashlib
import json
from collections import OrderedDict
from array import array
from dataclasses import dataclass
import torch

class BranchUnavailable(ValueError):
    pass


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True)
class NativeVersion:
    version_id: str
    tokens: tuple[int,...]
    salt: str
    fingerprint: str
    node: object
    receipt: object

class NativeBranchRegistry:
    def __init__(self,tree,allocator,copy_reposition,synchronize,*,key_factory,match_params,insert_params,model_identity,max_versions=64,max_pinned_tokens=32768,max_context=16384):
        self.tree,self.allocator=tree,allocator
        self.copy_reposition,self.synchronize=copy_reposition,synchronize
        self.key_factory,self.match_params,self.insert_params=key_factory,match_params,insert_params
        self.model_identity=model_identity
        self.max_versions,self.max_pinned_tokens,self.max_context=max_versions,max_pinned_tokens,max_context
        self.versions=OrderedDict();self.pinned_tokens=0
        self.copy_tokens=0;self.reposition_tokens=0
    def _tokens(self,tokens):
        if not isinstance(tokens,(list,tuple)) or len(tokens)>self.max_context or any(type(t) is not int or not 0<=t<2**31 for t in tokens):
            raise ValueError('Expected a bounded int32 token vector')
        return tuple(tokens)
    def _id(self,value):
        if not isinstance(value,str) or not value or len(value)>128:raise ValueError('Invalid native branch version ID')
        return value
    def _key(self,tokens,salt):
        return self.key_factory(array('q',tokens),cache_salt=salt)
    def _match(self,tokens,salt):
        return self.tree.match_prefix(self.match_params(key=self._key(tokens,salt)))
    def _room(self,count,protect=()):
        if count>self.max_pinned_tokens:raise ValueError('One branch exceeds the native pinned-token budget')
        protected=set(protect)
        while len(self.versions)>=self.max_versions or self.pinned_tokens+count>self.max_pinned_tokens:
            candidate=next((v for v in self.versions if v not in protected),None)
            if candidate is None:raise ValueError('Native branch budget is pinned by this operation’s sources')
            self.release(candidate)
    def _lookup(self,version_id):
        if version_id not in self.versions:raise BranchUnavailable('Native KV version is expired or released')
        version=self.versions[version_id]
        self.versions.move_to_end(version_id)
        match=self._match(version.tokens,version.salt)
        if len(match.device_indices)!=len(version.tokens):
            # A live lease must never disappear, including after a cache flush.
            raise RuntimeError('Native radix lease lost its pages; branch registry is invalid')
        return version,match
    def describe(self,version_id):
        version,_=self._lookup(version_id)
        return {'version_id':version.version_id,'salt':version.salt,'tokens':list(version.tokens),'fingerprint':version.fingerprint,'resident':True}
    def release(self,version_id):
        version=self.versions.pop(version_id,None)
        if version is None:return {'released':False}
        if version.node is not None:self.tree.dec_lock_ref(version.node,version.receipt)
        self.pinned_tokens-=len(version.tokens)
        return {'released':True}
    def clear(self):
        for version in list(self.versions):self.release(version)
    def capture(self,version_id,tokens,salt,operation):
        """Adopt an already-completed native prefill/decode prefix, acquiring a lease.

        No token is synthesized here. Missing prefix pages fail explicitly.
        The caller must prefill the final decoded token if SGLang has not done so.
        """
        version_id=self._id(version_id);tokens=self._tokens(tokens)
        if version_id in self.versions:raise ValueError('Native versions are immutable')
        expected='akv-native:'+fingerprint({'model':self.model_identity,'operation':operation})
        if salt!=expected:raise ValueError('Native capture namespace does not match its operation identity')
        match=self._match(tokens,salt)
        if len(match.device_indices)!=len(tokens):raise BranchUnavailable('Completed native prefix is not resident; no recomputation fallback')
        node=match.last_device_node if tokens else None
        receipt=self.tree.inc_lock_ref(node).to_dec_params() if node is not None else None
        try:
            self._room(len(tokens))
            self.versions[version_id]=NativeVersion(version_id,tokens,salt,expected.split(':')[-1],node,receipt)
            self.pinned_tokens+=len(tokens)
        except BaseException:
            if node is not None:self.tree.dec_lock_ref(node,receipt)
            raise
        return self.describe(version_id)
    def assemble(self,version_id,spans,operation):
        """Gather selected immutable source spans into private native pages.

        The native allocator evicts only unlocked tree pages. Sources stay leased
        until GPU copies finish. Native radix insertion becomes the page owner;
        before that point every allocation is private and must be freed on error.
        """
        version_id=self._id(version_id)
        if version_id in self.versions:raise ValueError('Native versions are immutable')
        if not isinstance(spans,list) or len(spans)>128:raise ValueError('Expected at most 128 native source spans')
        prepared=[];tokens=[];positions=[];sources=[];offset=0
        for item in spans:
            if not isinstance(item,dict) or set(item)!={'version_id','start','end'}:raise ValueError('Invalid native source span')
            version,match=self._lookup(self._id(item['version_id']))
            a,b=item['start'],item['end']
            if type(a) is not int or type(b) is not int or not 0<=a<b<=len(version.tokens):raise ValueError('Native span is out of range')
            prepared.append((version,match,a,b));sources.append(version.version_id)
            tokens.extend(version.tokens[a:b]);positions.extend(zip(range(a,b),range(offset,offset+b-a)));offset+=b-a
        tokens=self._tokens(tokens)
        # Include the complete ordered source identities even if an API caller
        # supplies the same operation label for two different permutations.
        provenance={'operation':operation,'sources':[{'fingerprint':v.fingerprint,'start':a,'end':b} for v,_,a,b in prepared]}
        salt='akv-native:'+fingerprint({'model':self.model_identity,'operation':provenance})
        if any(v.salt==salt for v,_,_,_ in prepared):raise ValueError('Destination must not alias a source namespace')
        leases=[];allocated=None;adopted=False;destination_node=None;destination_receipt=None
        try:
            for version,match,a,b in prepared:
                receipt=self.tree.inc_lock_ref(match.last_device_node).to_dec_params();leases.append((match.last_device_node,receipt))
            self._room(len(tokens),sources)
            existing=self._match(tokens,salt) if tokens else None
            if existing is not None and len(existing.device_indices):
                if len(existing.device_indices)!=len(tokens):
                    raise RuntimeError('Incomplete destination namespace; release/flush before retry')
                destination_node=existing.last_device_node
                destination_receipt=self.tree.inc_lock_ref(destination_node).to_dec_params()
                self.versions[version_id]=NativeVersion(version_id,tokens,salt,salt.split(':')[-1],destination_node,destination_receipt)
                self.pinned_tokens+=len(tokens)
                return {**self.describe(version_id),'copied_tokens':0,'repositioned_tokens':0,'operation':provenance}
            if tokens:
                self.allocator.evict_to_free_tokens(self.tree,len(tokens))
                allocated=self.allocator.alloc(len(tokens))
                if allocated is None:raise MemoryError('Native KV allocator cannot admit this branch; sources remain unchanged')
                source_slots=torch.cat([m.device_indices[a:b] for _,m,a,b in prepared])
                if len(allocated)!=len(tokens):raise RuntimeError('Native allocation length mismatch')
                pairs=torch.tensor(positions,dtype=torch.int32,device=allocated.device)
                self.copy_reposition(source_slots.to(torch.int32),allocated.to(torch.int32),pairs)
                self.synchronize()
                try:
                    result=self.tree.insert(self.insert_params(key=self._key(tokens,salt),value=allocated.to(torch.int64),chunked=True))
                except BaseException:
                    # Radix insertion may fail after linking a prefix. Recover
                    # ownership from the tree before recycling private pages.
                    published=self._match(tokens,salt).device_indices
                    owned_by_tree=len(published)
                    if owned_by_tree and not torch.equal(published,allocated[:owned_by_tree].to(published.dtype)):
                        # Unexpected alias: fail closed rather than free any page
                        # whose ownership cannot be established.
                        adopted=True
                        raise RuntimeError('Native publication failed with ambiguous page ownership')
                    if owned_by_tree:
                        adopted=True
                        self.allocator.free(allocated[owned_by_tree:])
                    raise
                # UnifiedRadixCache consumes the entire vector, including freeing
                # duplicate slices itself. Never free its reported prefix twice.
                adopted=True
                match=self._match(tokens,salt)
                if len(match.device_indices)!=len(tokens):raise RuntimeError('Native radix publication is incomplete')
                destination_node=match.last_device_node
                destination_receipt=self.tree.inc_lock_ref(destination_node).to_dec_params()
            self.versions[version_id]=NativeVersion(version_id,tokens,salt,salt.split(':')[-1],destination_node,destination_receipt)
            self.pinned_tokens+=len(tokens)
            self.copy_tokens+=len(tokens)
            moved=sum(a!=b for a,b in positions);self.reposition_tokens+=moved
            return {**self.describe(version_id),'copied_tokens':len(tokens),'repositioned_tokens':moved,'operation':provenance}
        except BaseException:
            if allocated is not None and not adopted:
                # Even a failed GPU dispatch may have enqueued writes. Never
                # recycle its destination pages before the stream is drained.
                self.synchronize();self.allocator.free(allocated)
            if destination_node is not None:self.tree.dec_lock_ref(destination_node,destination_receipt)
            raise
        finally:
            for node,receipt in reversed(leases):self.tree.dec_lock_ref(node,receipt)
    def stats(self):
        return {'versions':len(self.versions),'pinned_tokens':self.pinned_tokens,'copied_tokens':self.copy_tokens,'repositioned_tokens':self.reposition_tokens,'allocator_free_tokens':self.allocator.available_size()}
