"""CPU correctness checks for the AKV branch fork; no GPU or downloaded model."""
import sys
from pathlib import Path
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engines/akv'))
from akv.system.branching.engine import BranchEngine
from akv.system.branching.cache import CacheGone
from akv.system.sglang.srt.context_system.ir import ContextKeyData

class TinyTokenizer:
    eos_token_id=2
    def encode(self,text,add_special_tokens=False):return [ord(x)%120+3 for x in text]
    def decode(self,ids,skip_special_tokens=True):return ''.join(chr(x+32) for x in ids if x!=2)
    def apply_chat_template(self,messages,tokenize=True,add_generation_prompt=False,**kwargs):
        text=''.join(f'<{m["role"]}>{m["content"]}</>' for m in messages)
        if add_generation_prompt:text+='<assistant>'
        return (self.encode(text) if kwargs.get('return_dict',True) is False else {'input_ids':self.encode(text)}) if tokenize else text

@pytest.fixture
def engine():
    torch.manual_seed(7)
    config=Qwen3Config(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048)
    model=Qwen3ForCausalLM(config).float().eval()
    model.set_attn_implementation('sdpa')
    return BranchEngine(model,TinyTokenizer(),model_id='tiny-qwen3',revision='test',max_tokens=1024,max_cache_bytes=16*1024**2)

def refs(engine,v,order=None):
    messages=engine.get(v['version_id']).messages
    return [{'source_version':v['version_id'],'message_id':messages[i].id} for i in (range(len(messages)) if order is None else order)]

def test_native_radix_history_separates_permutations_imports_and_token_only_keys():
    keys=[ContextKeyData.from_branch([5,6],[0,1],[{'op':op,'source':'a','order':[1,0]}]) for op in ['drop','repos','permute','import','insert']]
    for i,a in enumerate(keys):
        assert a.match(a,0,0,2)==2
        for b in keys[i+1:]:assert a.match(b,0,0,2)==0
    plain=ContextKeyData.from_branch([5,6],[0,1],[])
    assert all(k.match(plain,0,0,2)==0 for k in keys)
    assert keys[2].match(ContextKeyData.from_branch([5,6],[0,1],[{'op':'permute','source':'a','order':[0,1]}]),0,0,2)==0

def test_identity_reuses_actual_kv_and_parent_is_immutable(engine):
    parent=engine.create([{'role':'user','content':'A'},{'role':'assistant','content':'B'}])
    source=engine._snapshot(parent['version_id']);copies=[x.keys.clone() for x in source.cache.layers]
    forwards=engine.total_prefilled
    child=engine.edit(parent['version_id'],refs(engine,parent))
    snapshot=engine._snapshot(child['version_id'])
    assert engine.total_prefilled==forwards
    assert child['stats']['reused_tokens']==parent['tokens']
    assert child['stats']['repositioned_tokens']==0
    for i,layer in enumerate(snapshot.cache.layers):
        assert torch.equal(layer.keys,copies[i]);assert torch.equal(layer.values,source.cache.layers[i].values)
        assert layer.keys.data_ptr()!=source.cache.layers[i].keys.data_ptr()
    engine.continue_chat(child['version_id'],'next',max_new_tokens=2)
    for i,layer in enumerate(source.cache.layers):assert torch.equal(layer.keys,copies[i])

def test_reorder_and_delete_gather_values_without_prefilling(engine):
    parent=engine.create([{'role':'user','content':'one'},{'role':'assistant','content':'two'},{'role':'user','content':'three'}])
    source=engine._snapshot(parent['version_id']);spans=engine.get(parent['version_id']).messages
    previous=engine.total_prefilled
    child=engine.edit(parent['version_id'],refs(engine,parent,[2,0]))
    result=engine._snapshot(child['version_id'])
    assert engine.total_prefilled==previous
    assert child['stats']['prefilled_tokens']==0
    assert child['stats']['repositioned_tokens']>0
    assert [m.content for m in engine.get(child['version_id']).messages]==['three','one']
    for i,layer in enumerate(result.cache.layers):
        expected=torch.cat([source.cache.layers[i].values[...,spans[j].start:spans[j].end,:] for j in [2,0]],-2)
        assert torch.equal(layer.values,expected)
    assert len(source.positions)==parent['tokens']

def test_key_phase_is_correct_for_permutation(engine):
    parent=engine.create([{'role':'user','content':'abc'},{'role':'assistant','content':'def'}])
    source=engine._snapshot(parent['version_id']);spans=engine.get(parent['version_id']).messages
    child=engine.edit(parent['version_id'],refs(engine,parent,[1,0]));result=engine._snapshot(child['version_id'])
    # Independent delta-angle reference for default unscaled RoPE.
    order=[*range(spans[1].start,spans[1].end),*range(spans[0].start,spans[0].end)]
    inv=engine.model.model.rotary_emb.inv_freq.double()
    angle=(torch.arange(len(order),dtype=torch.float64)-torch.tensor(order))[:,None]*inv[None,:]
    for i,layer in enumerate(result.cache.layers):
        original=source.cache.layers[i].keys[...,order,:].double();x,y=original.chunk(2,-1)
        c,s=angle.cos()[None,None,:,:],angle.sin()[None,None,:,:]
        expected=torch.cat([x*c-y*s,y*c+x*s],-1)
        torch.testing.assert_close(layer.keys.double(),expected,atol=2e-6,rtol=2e-5)

def test_insert_prefills_only_new_message_and_keeps_old_suffix(engine):
    parent=engine.create([{'role':'user','content':'left'},{'role':'assistant','content':'right'}])
    before=engine._snapshot(parent['version_id']);old=engine.get(parent['version_id']).messages
    selection=refs(engine,parent);selection.insert(1,{'role':'user','content':'inserted'})
    counter=engine.total_prefilled;child=engine.edit(parent['version_id'],selection)
    assert engine.total_prefilled-counter==len(engine._tokens({'role':'user','content':'inserted'}))
    assert child['stats']['prefilled_tokens']==engine.total_prefilled-counter
    new=engine.get(child['version_id']).messages;after=engine._snapshot(child['version_id'])
    assert [m.content for m in new]==['left','inserted','right']
    for i,layer in enumerate(after.cache.layers):
        assert torch.equal(layer.values[...,new[2].start:new[2].end,:],before.cache.layers[i].values[...,old[1].start:old[1].end,:])

def test_cross_chat_import_reuses_source_and_is_not_fresh_prefill(engine):
    a=engine.create([{'role':'user','content':'secret alpha'},{'role':'assistant','content':'conditioned'}])
    b=engine.create([{'role':'user','content':'other chat'}])
    counter=engine.total_prefilled
    joined=engine.edit(b['version_id'],refs(engine,b)+refs(engine,a,[1]))
    assert engine.total_prefilled==counter
    assert joined['stats']['reused_tokens']==b['tokens']+len(engine.get(a['version_id']).messages[1].token_ids)
    assert joined['parent_id']==b['version_id']
    assert any(op['op']=='import' for op in engine.get(joined['version_id']).program)
    source=engine._snapshot(a['version_id']);span=engine.get(a['version_id']).messages[1]
    fresh=engine.create([{'role':'assistant','content':'conditioned'}]);fresh_cache=engine._snapshot(fresh['version_id'])
    assert not torch.allclose(source.cache.layers[-1].values[...,span.start:span.end,:],fresh_cache.cache.layers[-1].values,atol=1e-7)

def test_invalid_edits_are_atomic_and_eviction_is_explicit(engine):
    parent=engine.create([{'role':'user','content':'A'}]);count=len(engine.versions);forward=engine.total_prefilled
    selection=refs(engine,parent)
    with pytest.raises(ValueError,match='Duplicate'):engine.edit(parent['version_id'],selection*2)
    with pytest.raises(ValueError,match='belong'):engine.edit(parent['version_id'],[{'source_version':parent['version_id'],'message_id':'invalid'}])
    assert len(engine.versions)==count and engine.total_prefilled==forward
    engine.max_cache_bytes=engine._snapshot(parent['version_id']).bytes+1
    another=engine.create([{'role':'user','content':'B'}])
    assert engine.inspect(parent['version_id'])['resident'] is False
    with pytest.raises(CacheGone,match='evicted'):engine.edit(parent['version_id'],selection)
    assert engine.inspect(another['version_id'])['resident']

def test_branch_continuation_only_prefills_new_tokens(engine):
    p=engine.create([{'role':'user','content':'old'}]);before=engine.total_prefilled
    result=engine.continue_chat(p['version_id'],'new',max_new_tokens=3)
    assert engine.total_prefilled-before==result['stats']['prefilled_tokens']
    assert result['stats']['reused_tokens']==p['tokens']
    assert result['stats']['decoded_tokens']==3
    assert result['messages'][-2]['content']=='new'
    assert result['messages'][-1]['role']=='assistant'
