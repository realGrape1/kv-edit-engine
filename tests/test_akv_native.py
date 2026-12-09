"""Native ownership fault injection without loading a Transformers model."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engines/akv'))
from akv.system.sglang.srt.context_system.branch_registry import NativeBranchRegistry,fingerprint,BranchUnavailable

class Allocator:
    def __init__(self):self.free_ids=list(range(1,1001));self.fail=False
    def available_size(self):return len(self.free_ids)
    def evict_to_free_tokens(self,tree,count):pass
    def alloc(self,n):
        if self.fail:return None
        ids=self.free_ids[:n];del self.free_ids[:n];return torch.tensor(ids)
    def free(self,ids):
        values=ids.tolist();assert not set(values)&set(self.free_ids),'double free';self.free_ids+=values

class Tree:
    def __init__(self):self.nodes={};self.fail_insert=False
    def key(self,tokens,cache_salt):return tuple(tokens),cache_salt
    def insert(self,p):
        if self.fail_insert:raise RuntimeError('injected insert failure')
        if p.key in self.nodes:return SimpleNamespace(prefix_len=len(p.key[0]))
        self.nodes[p.key]=SimpleNamespace(slots=p.value.clone(),locks=0)
        return SimpleNamespace(prefix_len=0)
    def match_prefix(self,p):
        n=self.nodes.get(p.key)
        return SimpleNamespace(device_indices=n.slots if n else torch.empty(0,dtype=torch.int64),last_device_node=n)
    def inc_lock_ref(self,n):
        n.locks+=1;receipt=object();n.__dict__.setdefault("receipts",set()).add(receipt)
        return SimpleNamespace(to_dec_params=lambda:receipt)
    def dec_lock_ref(self,n,receipt):
        n.receipts.remove(receipt);n.locks-=1;assert n.locks>=0

@pytest.fixture
def native():
    tree=Tree();allocator=Allocator();buffer=torch.arange(1001*4,dtype=torch.float32).reshape(1001,4);copies=[]
    def copy(source,dest,positions):
        assert not set(source.tolist())&set(dest.tolist())
        copies.append((source.clone(),dest.clone(),positions.clone()))
        buffer[dest.long()]=buffer[source.long()]
    registry=NativeBranchRegistry(tree,allocator,copy,lambda:None,key_factory=tree.key,match_params=lambda**k:SimpleNamespace(**k),insert_params=lambda**k:SimpleNamespace(**k),model_identity={'model':'test'},max_versions=16,max_pinned_tokens=100)
    def seed(name,tokens):
        operation={'op':'seed','id':name};salt='akv-native:'+fingerprint({'model':registry.model_identity,'operation':operation});slots=allocator.alloc(len(tokens))
        if tokens:tree.insert(SimpleNamespace(key=tree.key(tokens,cache_salt=salt),value=slots))
        return registry.capture(name,tokens,salt,operation)
    return SimpleNamespace(tree=tree,allocator=allocator,buffer=buffer,copies=copies,registry=registry,seed=seed)

def test_native_assemble_reuses_pages_without_model_execution_and_isolates_sources(native):
    n=native;r=n.registry;n.seed('a',[10,11,12]);n.seed('b',[20,21]);source_a=r._lookup('a')[1].device_indices.clone();source_values=n.buffer[source_a].clone()
    child=r.assemble('c',[{'version_id':'b','start':0,'end':2},{'version_id':'a','start':1,'end':3}],{'op':'permute'})
    assert child['tokens']==[20,21,11,12];assert child['copied_tokens']==4;assert child['repositioned_tokens']==2
    assert len(n.copies)==1
    assert torch.equal(n.buffer[source_a],source_values)
    copied=r._lookup('c')[1].device_indices
    assert torch.equal(n.buffer[copied][-2:],source_values[1:])
    assert not set(copied.tolist())&set(source_a.tolist())
    assert all(node.locks==1 for node in n.tree.nodes.values())

def test_operation_history_separates_native_radix_namespaces(native):
    n=native;n.seed('a',[5,5]);r=n.registry
    a=r.assemble('b',[{'version_id':'a','start':0,'end':1},{'version_id':'a','start':1,'end':2}],{'op':'permute'})
    b=r.assemble('c',[{'version_id':'a','start':1,'end':2},{'version_id':'a','start':0,'end':1}],{'op':'permute'})
    assert a['tokens']==b['tokens'];assert a['salt']!=b['salt']
    assert r._match(a['tokens'],'ordinary').device_indices.numel()==0

def test_allocation_failure_releases_temporary_source_leases(native):
    n=native;n.seed('a',[1,2]);n.allocator.fail=True;free=n.allocator.available_size()
    with pytest.raises(MemoryError):n.registry.assemble('x',[{'version_id':'a','start':0,'end':2}],{'op':'edit'})
    assert n.allocator.available_size()==free;assert len(n.registry.versions)==1
    assert all(node.locks==1 for node in n.tree.nodes.values())

def test_gpu_copy_failure_returns_private_pages_after_synchronization(native):
    n=native;n.seed('a',[1,2]);free=n.allocator.available_size();events=[]
    def fail(*args):events.append('copy');raise RuntimeError('injected copy failure')
    n.registry.copy_reposition=fail;n.registry.synchronize=lambda:events.append('sync')
    with pytest.raises(RuntimeError,match='copy failure'):n.registry.assemble('x',[{'version_id':'a','start':0,'end':2}],{'op':'edit'})
    assert events==['copy','sync'];assert n.allocator.available_size()==free;assert all(node.locks==1 for node in n.tree.nodes.values())

def test_invalid_spans_and_capture_do_not_publish(native):
    n=native;n.seed('a',[1,2]);free=n.allocator.available_size()
    with pytest.raises(ValueError,match='range'):n.registry.assemble('x',[{'version_id':'a','start':0,'end':3}],{})
    with pytest.raises(ValueError,match='namespace'):n.registry.capture('x',[1,2],'wrong',{})
    assert n.allocator.available_size()==free;assert list(n.registry.versions)==['a']

def test_release_and_budget_eviction_drop_native_locks(native):
    n=native;r=n.registry;r.max_versions=2;n.seed('a',[1]);n.seed('b',[2]);n.seed('c',[3]);assert 'a'not in r.versions
    assert sum(node.locks for node in n.tree.nodes.values())==2
    with pytest.raises(BranchUnavailable):r.describe('a')
    r.clear();assert r.pinned_tokens==0;assert all(node.locks==0 for node in n.tree.nodes.values())
    assert r.release('a')=={'released':False}

def test_duplicate_target_version_is_immutable(native):
    n=native;n.seed('a',[1]);free=n.allocator.available_size()
    with pytest.raises(ValueError,match='immutable'):n.registry.assemble('a',[],{})
    assert n.allocator.available_size()==free

def test_insert_failure_before_publication_returns_private_pages(native):
    n=native;n.seed('a',[1,2]);free=n.allocator.available_size();n.tree.fail_insert=True
    with pytest.raises(RuntimeError,match='insert failure'):n.registry.assemble('x',[{'version_id':'a','start':0,'end':2}],{'op':'edit'})
    assert n.allocator.available_size()==free;assert all(node.locks==1 for node in n.tree.nodes.values())

def test_partial_insert_failure_keeps_tree_owned_pages_and_frees_private_tail(native):
    n=native;n.seed('a',[1,2,3]);free=n.allocator.available_size();original=n.tree.insert
    def partial(p):
        prefix=SimpleNamespace(key=n.tree.key(list(p.key[0])[:1],cache_salt=p.key[1]),value=p.value[:1]);original(prefix)
        # Emulate prefix matching after a partial radix insertion.
        node=n.tree.nodes.pop(prefix.key);n.tree.nodes[p.key]=node
        raise RuntimeError('partial insert failure')
    n.tree.insert=partial
    with pytest.raises(RuntimeError,match='partial insert'):n.registry.assemble('x',[{'version_id':'a','start':0,'end':3}],{'op':'edit'})
    assert n.allocator.available_size()==free-1
    assert len(n.registry.versions)==1
    assert all(node.locks in (0,1) for node in n.tree.nodes.values())

class RuntimeProtocol:
    """Native Engine protocol fake: last sampled token initially has no KV."""
    def __init__(self):self.versions={};self.prefixes={};self.requests=[];self.calls=[]
    def collective_rpc(self,method,payload):
        import json
        assert method=='akv_branch_control';p=json.loads(payload);self.calls.append(p);action=p['action']
        if action=='info':return json.dumps({'model_identity':{'model':'test'},'backend':'akv-native-sglang'})
        if action=='release':self.versions.pop(p['version_id'],None);return '{}'
        if action=='view':
            if p['version_id']not in self.versions:raise AssertionError('expired or released')
            return json.dumps(self.versions[p['version_id']])
        if action=='assemble':
            sources=[];tokens=[]
            for s in p['spans']:
                source=self.versions[s['version_id']];tokens+=source['tokens'][s['start']:s['end']];sources.append({'fingerprint':source['fingerprint'],'start':s['start'],'end':s['end']})
            operation={'operation':p['operation'],'sources':sources};salt='akv-native:'+fingerprint({'model':{'model':'test'},'operation':operation});self.prefixes[salt]=tokens
        elif action=='capture':
            tokens=p['tokens'];salt=p['salt'];operation=p['operation'];assert self.prefixes.get(salt,[])[:len(tokens)]==tokens
        else:raise AssertionError(action)
        result={'version_id':p['version_id'],'tokens':tokens,'salt':salt,'fingerprint':salt.split(':')[-1],'operation':operation};self.versions[p['version_id']]=result;return json.dumps(result)
    def generate(self,*,input_ids,cache_salt,sampling_params,rid=None):
        previous=self.prefixes.get(cache_salt,[]);cached=0
        for a,b in zip(previous,input_ids):
            if a!=b:break
            cached+=1
        cached=min(cached,len(input_ids)-1)
        output=[42,2]if sampling_params['max_new_tokens']else[]
        self.prefixes[cache_salt]=input_ids+output[:-1]
        self.requests.append({'cached':cached,'forwarded':len(input_ids)-cached,'new':sampling_params['max_new_tokens']})
        return {'output_ids':output,'meta_info':{'cached_tokens':cached}}

class TextTokenizer:
    def apply_chat_template(self,messages,*,tokenize=True,add_generation_prompt=False,**kwargs):
        text=''.join(f'<{m["role"]}>{m["content"]}</>'for m in messages)+('<assistant>'if add_generation_prompt else'')
        return self.encode(text)if tokenize else text
    def encode(self,text,**kwargs):return[ord(c)%100+3 for c in text]
    def decode(self,ids,**kwargs):return'reply'

def test_native_adapter_materializes_only_missing_tail_and_preserves_parent():
    from akv.system.native.engine import NativeEngine
    runtime=RuntimeProtocol();engine=NativeEngine(runtime,TextTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'old'}]);messages=engine.get(parent['version_id']).messages
    child=engine.edit(parent['version_id'],[{'source_version':parent['version_id'],'message_id':messages[0].id},{'role':'user','content':'insert'}])
    assert child['stats']['prefilled_tokens']==len(engine._tokens({'role':'user','content':'insert'}))
    result=engine.continue_chat(child['version_id'],'question',max_new_tokens=2)
    assert result['stats']['native_final_token_prefill']==1
    assert result['stats']['reused_tokens']==child['tokens']
    assert runtime.requests[-1]['new']==0 and runtime.requests[-1]['forwarded']==1
    assert parent['messages']==engine.inspect(parent['version_id'])['messages']
    assert any(c['action']=='assemble'for c in runtime.calls)

def test_native_adapter_does_not_fallback_when_source_lease_is_gone():
    from akv.system.native.engine import NativeEngine
    from akv.system.branching.cache import CacheGone
    runtime=RuntimeProtocol();engine=NativeEngine(runtime,TextTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'old'}]);runtime.versions.clear();before=len(runtime.requests)
    with pytest.raises(CacheGone):engine.continue_chat(parent['version_id'],'new',max_new_tokens=2)
    assert len(runtime.requests)==before


def test_duplicate_operation_reuses_existing_native_namespace_without_allocation(native):
    n=native;n.seed('a',[1,2]);spans=[{'version_id':'a','start':0,'end':2}]
    first=n.registry.assemble('b',spans,{'op':'same'});free=n.allocator.available_size()
    second=n.registry.assemble('c',spans,{'op':'same'})
    assert first['salt']==second['salt'];assert second['copied_tokens']==0
    assert n.allocator.available_size()==free
    n.registry.clear();assert all(node.locks==0 for node in n.tree.nodes.values())


def snapshot_binding(native):
    from types import SimpleNamespace as NS
    native.registry.model_binding=NS(layers=[NS(layer_id=0,k_buffer=native.buffer.reshape(1001,1,4),v_buffer=(native.buffer+7).reshape(1001,1,4),rotary_dim=4,is_neox_style=True)],translator=NS(translate_full_attn_ids=lambda ids:ids))
    return native.registry.model_binding


def test_native_snapshot_roundtrip_preserves_exact_pages_and_conditioning(native,tmp_path):
    from akv.system.sglang.srt.context_system.branch_snapshot import export_snapshot,restore_snapshot
    n=native;r=n.registry;b=snapshot_binding(n);n.seed('source',[11,22,33])
    version,match=r._lookup('source');old=b.layers[0].k_buffer[match.device_indices].clone()
    metadata={'id':'source','chat_id':'chat','parent_id':'ancestor','fingerprint':version.fingerprint,'stats':{},'messages':[{'start':0,'end':3,'token_ids':[11,22,33],'conditioning':'original context'}]}
    path=tmp_path/'chat.akv';export_snapshot(r,path,'source',metadata)
    r.clear();assert restore_snapshot(r,path)==metadata
    restored,match=r._lookup('source');assert torch.equal(b.layers[0].k_buffer[match.device_indices],old)
    assert restored.fingerprint==version.fingerprint and restored.salt!=version.salt
    # A restored branch can itself be saved and restored again.
    export_snapshot(r,path,'source',metadata);r.clear();restore_snapshot(r,path)
    assert torch.equal(b.layers[0].k_buffer[r._lookup('source')[1].device_indices],old)
    r.clear();assert all(node.locks==0 for node in n.tree.nodes.values())


def test_native_snapshot_rejects_wrong_model_and_corruption_before_allocation(native,tmp_path):
    from akv.system.sglang.srt.context_system.branch_snapshot import export_snapshot,restore_snapshot
    import zipfile
    n=native;r=n.registry;snapshot_binding(n);n.seed('source',[1,2]);version,_=r._lookup('source')
    metadata={'id':'source','fingerprint':version.fingerprint,'messages':[{'start':0,'end':2,'token_ids':[1,2]}]}
    path=tmp_path/'chat.akv';export_snapshot(r,path,'source',metadata);r.clear();free=n.allocator.available_size()
    r.model_identity={'model':'different'}
    with pytest.raises(ValueError,match='configuration'):restore_snapshot(r,path)
    r.model_identity={'model':'test'}
    with zipfile.ZipFile(path)as z:entries={name:z.read(name)for name in z.namelist()}
    entries['0.k']=bytes(len(entries['0.k']))
    with zipfile.ZipFile(path,'w')as z:
        for name,raw in entries.items():z.writestr(name,raw)
    with pytest.raises(ValueError,match='checksum'):restore_snapshot(r,path)
    assert n.allocator.available_size()==free and not r.versions


def test_native_snapshot_restore_copy_failure_does_not_leak_pages(native,tmp_path):
    from akv.system.sglang.srt.context_system.branch_snapshot import export_snapshot,restore_snapshot
    n=native;r=n.registry;snapshot_binding(n);n.seed('source',[1]);version,_=r._lookup('source')
    path=tmp_path/'chat.akv';export_snapshot(r,path,'source',{'id':'source','fingerprint':version.fingerprint,'messages':[{'start':0,'end':1,'token_ids':[1]}]});r.clear()
    free=n.allocator.available_size();n.tree.fail_insert=True
    with pytest.raises(RuntimeError,match='insert failure'):restore_snapshot(r,path)
    assert n.allocator.available_size()==free and not r.versions


@pytest.mark.parametrize('native_reason,expected', [({'type':'length','length':2},'length'),({'type':'matched','matched':2},'stop')])
def test_native_continuation_preserves_runtime_finish_reason(native_reason,expected):
    from akv.system.native.engine import NativeEngine
    runtime=RuntimeProtocol();original=runtime.generate
    def generate(**kwargs):
        result=original(**kwargs)
        result['meta_info']['finish_reason']=native_reason if kwargs['sampling_params']['max_new_tokens'] else {'type':'length','length':0}
        return result
    runtime.generate=generate
    engine=NativeEngine(runtime,TextTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'old'}])
    child=engine.continue_chat(parent['version_id'],'new',max_new_tokens=2)
    assert child['finish_reason']==expected
    assert child['stats']['native_finish_reason']==native_reason


def test_reconstruction_comparison_forces_full_prefill_without_publishing_baseline():
    from akv.system.native.engine import NativeEngine
    runtime=RuntimeProtocol();engine=NativeEngine(runtime,TextTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'first'},{'role':'assistant','content':'second'}])
    old=engine.inspect(parent['version_id'])
    selection=[{'source_version':parent['version_id'],'message_id':m['id']}for m in reversed(parent['messages'])]
    result=engine.edit_with_comparison(parent['version_id'],selection)
    comparison=result['stats']['comparison']
    assert comparison['kv_operations']['forwarded_tokens']==0
    assert comparison['fresh_reconstruction']['forwarded_tokens']==result['tokens']
    assert comparison['fresh_reconstruction']['cached_tokens']==0
    assert comparison['kv_operations']['elapsed_ms']>=0 and comparison['fresh_reconstruction']['elapsed_ms']>=0
    assert len(engine.versions)==2 and len(runtime.versions)==2
    assert engine.inspect(parent['version_id'])==old
    assert runtime.requests[-1]['new']==0
    # Repeating identical input must still measure a cold namespace.
    again=engine.edit_with_comparison(parent['version_id'],selection)
    assert again['stats']['comparison']['fresh_reconstruction']['cached_tokens']==0


def test_reconstruction_diagnostic_failure_preserves_successful_edit():
    from akv.system.native.engine import NativeEngine
    runtime=RuntimeProtocol();engine=NativeEngine(runtime,TextTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'old'}])
    original=engine._generate
    def fail(ids,salt,*args,**kwargs):
        if salt.startswith('akv-benchmark:'):raise RuntimeError('baseline fault')
        return original(ids,salt,*args,**kwargs)
    engine._generate=fail
    result=engine.edit_with_comparison(parent['version_id'],[{'source_version':parent['version_id'],'message_id':parent['messages'][0]['id']}])
    assert result['resident'] and result['stats']['comparison']['error']=='baseline fault'
    assert len(engine.versions)==2

class ByteTokenizer:
    """Exercise multi-token Unicode without downloading a model tokenizer."""
    def apply_chat_template(self,messages,*,tokenize=True,**kwargs):
        text=''.join(f'<{m["role"]}>{m["content"]}</>' for m in messages)
        return list(text.encode()) if tokenize else text
    def decode(self,ids,**kwargs):return bytes(ids).decode('utf-8',errors='replace')


def test_partial_deletion_reuses_only_kept_native_spans_without_forwarding():
    from akv.system.native.engine import NativeEngine
    runtime=RuntimeProtocol();engine=NativeEngine(runtime,ByteTokenizer(),model_id='test',revision='test')
    parent=engine.create([{'role':'user','content':'alpha DELETE omega'},{'role':'assistant','content':'kept'}])
    message=engine.get(parent['version_id']).messages[0]
    # Delete an interior substring; leave both sides and all framing in place.
    start=len('<user>alpha ');end=start+len('DELETE ')
    ranges=[[0,start],[end,len(message.token_ids)]]
    before=len(runtime.requests)
    child=engine.edit(parent['version_id'],[{'source_version':parent['version_id'],'message_id':message.id,'token_ranges':ranges}])
    result=engine.get(child['version_id']).messages[0]
    assert result.content=='alpha omega'
    assert result.token_ids==message.token_ids[:start]+message.token_ids[end:]
    assert result.id!=message.id
    assert child['stats']['prefilled_tokens']==0 and len(runtime.requests)==before
    assert child['stats']['reused_tokens']==len(result.token_ids)
    assembly=next(c for c in reversed(runtime.calls) if c['action']=='assemble')
    assert assembly['spans']==[{'version_id':parent['version_id'],'start':0,'end':start},{'version_id':parent['version_id'],'start':end,'end':len(message.token_ids)}]
    assert engine.get(parent['version_id']).messages[0]==message
    # A second edit can trim the already-trimmed version, without retokenizing it.
    second=engine.edit(child['version_id'],[{'source_version':child['version_id'],'message_id':result.id,'token_ranges':[[0,len('<user>alpha')],[len('<user>alpha '),len(result.token_ids)]]}])
    assert engine.get(second['version_id']).messages[0].content=='alphaomega'


def test_partial_deletion_preserves_unicode_groups_and_protects_framing():
    from akv.system.native.engine import Message
    from akv.system.native.partial_message import deletion_spans,trim_message
    tokenizer=ByteTokenizer();content='a😀éz';ids=tuple(tokenizer.apply_chat_template([{'role':'user','content':content}]))
    message=Message('id','user',content,ids,0,len(ids),'condition')
    spans=deletion_spans(tokenizer,ids,content,'user')
    assert [s[:2] for s in spans]==[(0,1),(1,3),(3,4),(4,5)]
    _,_,a,b=spans[1]
    assert trim_message(tokenizer,message,[[0,a],[b,len(ids)]])[1]=='aéz'
    with pytest.raises(ValueError,match='framing'):
        trim_message(tokenizer,message,[[0,a],[a+1,len(ids)]])
    with pytest.raises(ValueError,match='framing'):
        trim_message(tokenizer,message,[[1,len(ids)]])
    for invalid in ([[0,len(ids)+1]],[[0,3],[2,5]],[[False,3]],[]):
        with pytest.raises(ValueError):trim_message(tokenizer,message,invalid)


def test_partial_deletion_text_matching_cannot_select_role_or_footer():
    from akv.system.native.partial_message import deletion_spans
    tokenizer=ByteTokenizer()
    for text in ('user','/','<>'):
        ids=tuple(tokenizer.apply_chat_template([{'role':'user','content':text}]))
        spans=deletion_spans(tokenizer,ids,text,'user')
        assert spans[0][2]==len('<user>')
        assert spans[-1][3]==len('<user>'+text)


def test_literal_replacement_character_cannot_be_split_into_invalid_utf8():
    from akv.system.native.partial_message import deletion_spans
    tokenizer=ByteTokenizer();text='a\ufffdb'
    ids=tuple(tokenizer.apply_chat_template([{'role':'user','content':text}]))
    spans=deletion_spans(tokenizer,ids,text,'user')
    middle=spans[1]
    assert middle[:2]==(1,2) and middle[3]-middle[2]==3
