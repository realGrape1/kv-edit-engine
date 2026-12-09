"""On-device numerical and accounting checks, reusing the loaded serving model."""
import torch

def validate(engine):
    def refs(v,indices=None):
        m=engine.get(v['version_id']).messages
        return [{'source_version':v['version_id'],'message_id':m[i].id} for i in (range(len(m)) if indices is None else indices)]
    base=engine.create([{'role':'system','content':'You are a concise assistant.'},{'role':'user','content':'The code name is COPPERFINCH.'},{'role':'assistant','content':'I will remember COPPERFINCH.'}])
    source=engine._snapshot(base['version_id'])
    oldkeys=[l.keys.clone() for l in source.cache.layers];oldvalues=[l.values.clone() for l in source.cache.layers]
    reports={}
    def check(name,selection,expected_new=0):
        before=engine.total_prefilled
        child=engine.edit(base['version_id'],selection)
        assert engine.total_prefilled-before==expected_new
        assert child['stats']['prefilled_tokens']==expected_new
        for layer,k,v in zip(source.cache.layers,oldkeys,oldvalues):
            assert torch.equal(layer.keys,k) and torch.equal(layer.values,v),'Source mutated'
        reports[name]=child['stats'];return child
    identity=check('identity',refs(base))
    for a,b in zip(source.cache.layers,engine._snapshot(identity['version_id']).cache.layers):
        assert torch.equal(a.keys,b.keys) and torch.equal(a.values,b.values)
    reordered=check('reorder',refs(base,[0,2,1]))
    deleted=check('delete',refs(base,[0,2]))
    inserted=refs(base);new={'role':'user','content':'An inserted note says BLUEJAY.'};inserted.insert(2,new)
    added=check('insert',inserted,len(engine._tokens(new)))
    other=engine.create([{'role':'user','content':'Another chat says the place is Zurich.'},{'role':'assistant','content':'The place is Zurich.'}])
    imported=check('cross_chat_import',refs(base)+refs(other,[1]))
    # Confirm values for every reused span are copied bit-for-bit from its source.
    for child in [reordered,deleted,added,imported]:
        target=engine.get(child['version_id']);snap=engine._snapshot(target.id)
        for m in target.messages:
            old=next((x for x in engine.get(base['version_id']).messages if x.id==m.id),None)
            oldsnap=source
            if old is None:
                old=next((x for x in engine.get(other['version_id']).messages if x.id==m.id),None);oldsnap=engine._snapshot(other['version_id'])
            if old is not None:
                for a,b in zip(snap.cache.layers,oldsnap.cache.layers):
                    assert torch.equal(a.values[...,m.start:m.end,:],b.values[...,old.start:old.end,:])
    continuation=engine.continue_chat(reordered['version_id'],'What code name was mentioned? Answer briefly.',max_new_tokens=48)
    fresh=engine.create([{'role':m['role'],'content':m['content']} for m in reordered['messages']])
    fresh_reply=engine.continue_chat(fresh['version_id'],'What code name was mentioned? Answer briefly.',max_new_tokens=48)
    reports['continuation']=continuation['stats'];reports['cached_answer']=continuation['answer'];reports['fresh_answer']=fresh_reply['answer']
    reports['fresh_prefill_tokens']=fresh['stats']['prefilled_tokens']
    reports['fresh_and_cached_answers_equal']=continuation['answer']==fresh_reply['answer']
    reports['parent_unchanged']=all(torch.equal(l.keys,k) and torch.equal(l.values,v) for l,k,v in zip(source.cache.layers,oldkeys,oldvalues))
    reports['values_preserved']=True;reports['model']=engine.model_id;reports['revision']=engine.revision;reports['dtype']=str(engine.model.dtype)
    reports['gpu']=torch.cuda.get_device_name();reports['peak_allocated_bytes']=torch.cuda.max_memory_allocated();reports['passed']=True
    # The verification chats are private test state, not user sessions.
    engine.versions.clear();engine.resident.clear();engine.radix.entries.clear();engine.resident_bytes=0
    return reports
