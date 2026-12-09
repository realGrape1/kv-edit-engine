"""Live checks whose K/V, logits and counts all come from native SGLang."""
def validate(engine):
    def references(v,indices=None):
        messages=engine.get(v['version_id']).messages
        return [{'source_version':v['version_id'],'message_id':messages[i].id}for i in(range(len(messages))if indices is None else indices)]
    def audit(v,span=None):
        return engine.control('audit',version_id=v['version_id'],**({'start':span.start,'end':span.end}if span else{}))
    base=engine.create([{'role':'system','content':'Answer briefly.'},{'role':'user','content':'Remember COPPERFINCH.'},{'role':'assistant','content':'COPPERFINCH is the code name.'}])
    original=audit(base);reports={}
    identity=engine.edit(base['version_id'],references(base));same=audit(identity)
    assert same['key_sha256']==original['key_sha256'] and same['value_sha256']==original['value_sha256']
    cases=[('identity',identity),('reorder',engine.edit(base['version_id'],references(base,[0,2,1]))),('delete',engine.edit(base['version_id'],references(base,[0,2])))]
    other=engine.create([{'role':'user','content':'A separate conversation says Zurich.'},{'role':'assistant','content':'Zurich.'}])
    cases.append(('import',engine.edit(base['version_id'],references(base)+references(other,[1]))))
    selection=references(base);new={'role':'user','content':'Inserted note: BLUEJAY.'};selection.insert(2,new)
    inserted=engine.edit(base['version_id'],selection);cases.append(('insert',inserted))
    comparisons=[]
    for name,child in cases:
        if name!='insert':assert child['stats']['prefilled_tokens']==0,child
        else:assert child['stats']['prefilled_tokens']==len(engine._tokens(new)),child
        assert audit(base)['key_sha256']==original['key_sha256'] and audit(base)['value_sha256']==original['value_sha256']
        for m in engine.get(child['version_id']).messages:
            for source in (base,other):
                old=next((x for x in engine.get(source['version_id']).messages if x.id==m.id),None)
                if old is not None:
                    assert audit(source,old)['value_sha256']==audit(child,m)['value_sha256']
                    comparison=engine.control('compare',source_version=source['version_id'],target_version=child['version_id'],source_start=old.start,source_end=old.end,target_start=m.start)
                    assert comparison['keys_match_reference'] and comparison['values_bit_identical'],comparison
                    comparisons.append(comparison)
        reports[name]=child['stats']
    # Partial deletion gathers interior slices from the same native message.
    from .partial_message import deletion_spans
    message=engine.get(base['version_id']).messages[1]
    editable=deletion_spans(engine.tokenizer,message.token_ids,message.content,message.role)
    assert editable,'Expected alignable Qwen message content'
    _,_,a,b=editable[len(editable)//2]
    selection=references(base);selection[1]['token_ranges']=[[0,a],[b,len(message.token_ids)]]
    trimmed=engine.edit(base['version_id'],selection)
    assert trimmed['stats']['prefilled_tokens']==0
    assert trimmed['tokens']==base['tokens']-(b-a)
    destination=engine.get(trimmed['version_id']).messages[1]
    cursor=destination.start
    for left,right in ((0,a),(b,len(message.token_ids))):
        check=engine.control('compare',source_version=base['version_id'],target_version=trimmed['version_id'],source_start=message.start+left,source_end=message.start+right,target_start=cursor)
        assert check['keys_match_reference'] and check['values_bit_identical'],check
        cursor+=right-left
    assert audit(base)['key_sha256']==original['key_sha256']
    reports['partial_delete']=trimmed['stats']
    continuation=engine.continue_chat(cases[1][1]['version_id'],'What code name was mentioned?',max_new_tokens=24)
    assert continuation['stats']['reused_tokens']==base['tokens']
    assert continuation['stats']['native_final_token_prefill']<=1
    reports['continuation']=continuation['stats'];reports['answer']=continuation['answer']
    reports['source_invariant']=audit(base)['key_sha256']==original['key_sha256'] and audit(base)['value_sha256']==original['value_sha256']
    reports['values_bit_identical']=True
    reports['native_rope_comparisons']=len(comparisons)
    reports['native_rope_max_abs_error']=max(x['max_key_abs_error'] for x in comparisons)
    # Ordinary calls must still run and cannot accidentally match edited salts.
    deltas,usage=engine.ordinary_generate({'model':engine.model_id,'messages':[{'role':'user','content':'Say hello.'}],'max_tokens':12,'temperature':0},None)
    reports['ordinary_answer']=''.join(d.get('content','')for d in deltas);reports['ordinary_usage']=usage
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory(prefix='akv-snapshot-validation-')as directory:
        saved=continuation['version_id'];snapshot_before=audit(continuation)
        path=Path(directory)/'chat.akv'
        export=engine.export_snapshot(saved,path)
        engine.control('clear');engine.versions.clear()
        restored=engine.restore_snapshot(path)
        snapshot_after=audit(restored)
        assert snapshot_before['key_sha256']==snapshot_after['key_sha256']
        assert snapshot_before['value_sha256']==snapshot_after['value_sha256']
        reply=engine.continue_chat(saved,'Repeat the code name.',max_new_tokens=16)
        assert reply['stats']['reused_tokens']==restored['tokens']
        reports['snapshot']={'bytes':export['bytes'],'keys_bit_identical':True,'values_bit_identical':True,'restore_prefilled_tokens':0,'continuation':reply['stats']}
    before=engine.control('info');engine.control('clear');after=engine.control('info')
    assert after['pinned_tokens']==0 and after['versions']==0
    reports['leases_before_clear']=before['pinned_tokens'];reports['leases_after_clear']=after['pinned_tokens']
    # Releasing native leases makes pages evictable; the native pool, not the
    # adapter, decides exactly when unlocked radix pages are reclaimed.
    reports['native_model_class']=before['model_identity']['native_model_class'];reports['backend']=before['backend'];reports['model']=engine.model_id;reports['revision']=engine.revision;reports['passed']=True
    engine.versions.clear()
    return reports
