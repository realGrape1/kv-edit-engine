"""Tokenizer/API adapter. All model execution and KV storage lives in SGLang.

The scheduler RPC registry owns leases on native radix pages. This adapter holds
only text/token metadata. It never loads a Transformers model or tensor KV cache.
"""
from __future__ import annotations
import json
import time
import uuid
import threading
from collections import OrderedDict
from dataclasses import dataclass
from .partial_message import deletion_spans,trim_message
from ..sglang.srt.context_system.branch_registry import fingerprint,BranchUnavailable
from ..branching.cache import CacheGone

@dataclass(frozen=True)
class Message:
    id:str
    role:str
    content:str
    token_ids:tuple
    start:int
    end:int
    conditioning:str

@dataclass(frozen=True)
class Version:
    id:str
    chat_id:str
    parent_id:str|None
    messages:tuple
    stats:dict
    fingerprint:str

class NativeEngine:
    partial_deletion=True
    def __init__(self,runtime,tokenizer,*,model_id,revision,max_tokens=16384,max_versions=32):
        self.runtime,self.tokenizer=runtime,tokenizer
        self.model_id,self.revision=model_id,revision
        self.max_tokens,self.max_versions=max_tokens,max_versions
        self.versions=OrderedDict();self.total_prefilled=0;self.total_decoded=0
        self.info=self.control('info');self.model_identity=self.info['model_identity']
        self.resident_bytes=0  # Native pool is preallocated; health exposes actual native accounting separately.
    def control(self,action,**params):
        payload=json.dumps({'action':action,**params},separators=(',',':'))
        for attempt in range(40):
            try:return json.loads(self.runtime.collective_rpc('akv_branch_control',payload=payload))
            except (AssertionError,RuntimeError) as error:
                if 'idle scheduler boundary' in str(error) and attempt<39:time.sleep(.05);continue
                if 'expired or released' in str(error) or 'not resident' in str(error):raise CacheGone(str(error)) from error
                raise
    def _check_length(self,count):
        if count>self.max_tokens:raise ValueError(f'Cache exceeds {self.max_tokens} tokens')
    def _tokens(self,m):return tuple(self.tokenizer.apply_chat_template([m],tokenize=True,return_dict=False,add_generation_prompt=False,enable_thinking=False))
    def _validate(self,m):
        if not isinstance(m,dict) or m.get('role') not in ('system','user','assistant') or not isinstance(m.get('content'),str) or len(m['content'])>64000:raise ValueError('Expected bounded system/user/assistant text message')
        return {'role':m['role'],'content':m['content']}
    def get(self,version_id):
        if version_id not in self.versions:raise CacheGone('Native cache version is absent or expired')
        return self.versions[version_id]
    def inspect(self,version_id):
        version=self.get(version_id)
        try:self.control('view',version_id=version_id);resident=True
        except CacheGone:resident=False
        return {'version_id':version.id,'chat_id':version.chat_id,'parent_id':version.parent_id,'messages':[{'id':m.id,'role':m.role,'content':m.content,'tokens':m.end-m.start,'conditioning':m.conditioning,'deletion_spans':[list(span) for span in deletion_spans(self.tokenizer,m.token_ids,m.content,m.role)]}for m in version.messages],
                'resident':resident,'tokens':sum(len(m.token_ids)for m in version.messages),'stats':version.stats,'history_fingerprint':version.fingerprint,'backend':'akv-native-sglang','semantics':'Retained-state cache edit, not fresh-prefill equivalence'}
    def _generate(self,ids,salt,max_new_tokens=0,temperature=0,stop=None):
        if not ids:return {'output_ids':[],'text':'','meta_info':{'cached_tokens':0,'prompt_tokens':0}}
        request_id='akv-native-'+uuid.uuid4().hex
        finished=threading.Event();cancelled=threading.Event()
        def monitor():
            while not finished.wait(.1):
                if stop.is_set():
                    cancelled.set()
                    self.runtime.loop.call_soon_threadsafe(self.runtime.tokenizer_manager.abort_request,request_id)
                    return
        watcher=None
        if stop is not None:
            if stop.is_set():raise InterruptedError('Native request cancelled before admission')
            watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
        try:
            result=self.runtime.generate(input_ids=list(ids),cache_salt=salt,rid=request_id,sampling_params={'max_new_tokens':max_new_tokens,'temperature':temperature,'skip_special_tokens':False})
        finally:
            finished.set()
            if watcher is not None:watcher.join(timeout=1)
        if cancelled.is_set():raise InterruptedError('Native request cancelled; no new cache version published')
        if isinstance(result,list):raise RuntimeError('Expected a single native generation')
        meta=result.get('meta_info',{})
        if (meta.get('finish_reason') or {}).get('type')=='abort':raise RuntimeError('Native request aborted: '+str(meta['finish_reason']))
        cached=meta.get('cached_tokens')
        if type(cached) is not int or not 0<=cached<=len(ids):raise RuntimeError('Native runtime did not report valid cached-token accounting')
        forwarded=len(ids)-cached;self.total_prefilled+=forwarded
        self.total_decoded+=len(result.get('output_ids',[]))
        result['_forwarded_prompt_tokens']=forwarded;result['_cached_prompt_tokens']=cached
        return result
    def _capture(self,version_id,ids,salt,operation):
        return self.control('capture',version_id=version_id,tokens=list(ids),salt=salt,operation=operation)
    def _salt(self,operation):return 'akv-native:'+fingerprint({'model':self.model_identity,'operation':operation})
    def _publish(self,version_id,messages,native,stats,parent=None,chat=None):
        self.versions[version_id]=Version(version_id,chat or uuid.uuid4().hex,parent,tuple(messages),dict(stats),native['fingerprint'])
        while len(self.versions)>self.max_versions:
            old,_=self.versions.popitem(last=False);self.control('release',version_id=old)
        return self.inspect(version_id)
    def create(self,messages):
        if not isinstance(messages,list)or len(messages)>128:raise ValueError('Expected at most 128 messages')
        clean=[self._validate(m)for m in messages];chunks=[self._tokens(m)for m in clean];ids=[t for c in chunks for t in c];self._check_length(len(ids))
        version_id=uuid.uuid4().hex;operation={'op':'root','request':version_id,'messages':clean};salt=self._salt(operation)
        result=self._generate(ids,salt);native=self._capture(version_id,ids,salt,operation)
        cursor=0;spans=[]
        for m,chunk in zip(clean,chunks):
            spans.append(Message(uuid.uuid4().hex,m['role'],m['content'],chunk,cursor,cursor+len(chunk),native['fingerprint']));cursor+=len(chunk)
        return self._publish(version_id,spans,native,{'prefilled_tokens':result.get('_forwarded_prompt_tokens',0),'reused_tokens':result.get('_cached_prompt_tokens',0),'repositioned_tokens':0,'decoded_tokens':0,'native_scheduler':True})
    def edit_with_comparison(self,parent_id,selection):
        """One-shot preparation benchmark; baseline never replaces the branch.

        Timings are synchronized backend wall time, including scheduler RPCs,
        not GPU kernel-only time or HTTP/network latency. Baseline uses exactly
        the resulting token sequence and a fresh salt to force a full prefill.
        """
        self.control('info')  # Drain the GPU stream outside the timed interval.
        started=time.perf_counter()
        result=self.edit(parent_id,selection)
        kv_ms=(time.perf_counter()-started)*1000
        version=self.get(result['version_id'])
        ids=[token for message in version.messages for token in message.token_ids]
        comparison={'scope':'history preparation; no decoding','samples':1,
                    'timing':'synchronized backend wall time; excludes HTTP/network',
                    'kv_operations':{'elapsed_ms':kv_ms,'forwarded_tokens':result['stats']['prefilled_tokens']},
                    'same_token_sequence':True,'semantics_equivalent':False}
        try:
            # No version/capture: baseline pages stay unlocked and evictable.
            # Unique namespace prevents even ordinary native prefix-cache reuse.
            self.control('info')
            started=time.perf_counter()
            baseline=self._generate(ids,'akv-benchmark:'+uuid.uuid4().hex)
            self.control('info')
            baseline_ms=(time.perf_counter()-started)*1000
            cached=baseline.get('_cached_prompt_tokens',0)
            forwarded=baseline.get('_forwarded_prompt_tokens',0)
            if cached or forwarded!=len(ids):raise RuntimeError('Fresh reconstruction unexpectedly reused tokens')
            comparison['fresh_reconstruction']={'elapsed_ms':baseline_ms,'forwarded_tokens':forwarded,'cached_tokens':cached}
            comparison['forwarded_tokens_saved']=forwarded-result['stats']['prefilled_tokens']
        except Exception as error:
            # The user's committed edit survives a diagnostic-only failure.
            comparison['error']=str(error)
        version.stats['comparison']=comparison
        return self.inspect(version.id)

    def edit(self,parent_id,selection):
        parent=self.get(parent_id)
        if not isinstance(selection,list)or len(selection)>128:raise ValueError('Expected at most 128 selected messages')
        prepared=[];seen=set();count=0
        for item in selection:
            if not isinstance(item,dict):raise ValueError('Invalid message selection')
            if 'source_version'in item:
                source=self.get(item['source_version']);self.control('view',version_id=source.id)
                message=next((m for m in source.messages if m.id==item.get('message_id')),None)
                if message is None:raise ValueError('Message is not in source version')
                if message.id in seen:raise ValueError('Duplicate message reference')
                seen.add(message.id)
                original_id=message.id
                ranges=[(0,len(message.token_ids))]
                if 'token_ranges' in item:
                    ranges,text=trim_message(self.tokenizer,message,item['token_ranges'])
                    if ranges!=[(0,len(message.token_ids))]:
                        ids=tuple(t for a,b in ranges for t in message.token_ids[a:b])
                        message=Message(uuid.uuid4().hex,message.role,text,ids,message.start,message.end,message.conditioning)
                provenance={'version':source.id,'id':original_id,'ranges':[list(r) for r in ranges]}
                prepared.append(('cached',message,provenance));count+=len(message.token_ids)
            else:
                message=self._validate(item);chunk=self._tokens(message);prepared.append(('new',message,chunk));count+=len(chunk)
        self._check_length(count)
        operation={'op':'branch','parent':parent.fingerprint,'selection':[x[2] if x[0]=='cached'else{'new':x[1]}for x in prepared]}
        spans=[];messages=[];cursor=0;prefilled=0;reused=0;repositioned=0;temporary=[]
        try:
            for kind,message,source in prepared:
                if kind=='cached':
                    for a,b in source['ranges']:
                        spans.append({'version_id':source['version'],'start':message.start+a,'end':message.start+b})
                        repositioned+=sum(old!=new for old,new in zip(range(message.start+a,message.start+b),range(cursor,cursor+b-a)))
                        cursor+=b-a
                    start=cursor-len(message.token_ids)
                    messages.append(Message(message.id,message.role,message.content,message.token_ids,start,cursor,message.conditioning))
                    reused+=len(message.token_ids)
                else:
                    stage_id=uuid.uuid4().hex;stage=self.control('assemble',version_id=stage_id,spans=spans,operation={**operation,'stage':len(messages)});temporary.append(stage_id)
                    ids=stage['tokens']+list(source)
                    result=self._generate(ids,stage['salt']);prefilled+=result.get('_forwarded_prompt_tokens',0)
                    # All old-prefix tokens must have been reused by native admission.
                    if result.get('_cached_prompt_tokens',0)<cursor:raise RuntimeError('Native inserted-span prefill unexpectedly recomputed old context')
                    materialized_id=uuid.uuid4().hex
                    captured=self._capture(materialized_id,ids,stage['salt'],stage['operation']);temporary.append(materialized_id)
                    messages.append(Message(uuid.uuid4().hex,message['role'],message['content'],source,cursor,cursor+len(source),captured['fingerprint']))
                    cursor+=len(source);spans=[{'version_id':materialized_id,'start':0,'end':cursor}]
            version_id=uuid.uuid4().hex;native=self.control('assemble',version_id=version_id,spans=spans,operation=operation)
            return self._publish(version_id,messages,native,{'prefilled_tokens':prefilled,'reused_tokens':reused,'repositioned_tokens':repositioned,'decoded_tokens':0,'native_scheduler':True},parent=parent_id)
        finally:
            for version_id in reversed(temporary):self.control('release',version_id=version_id)
    def continue_chat(self,parent_id,content,*,max_new_tokens=256,temperature=0,stop=None):
        parent=self.get(parent_id);self.control('view',version_id=parent_id)
        message=self._validate({'role':'user','content':content});user_ids=self._tokens(message)
        if type(max_new_tokens)is not int or not 1<=max_new_tokens<=1024:raise ValueError('max_new_tokens must be 1..1024')
        if not isinstance(temperature,(int,float))or not 0<=temperature<=2:raise ValueError('temperature must be 0..2')
        plain=self.tokenizer.apply_chat_template([{'role':'user','content':''}],tokenize=False,add_generation_prompt=False,enable_thinking=False)
        prompt=self.tokenizer.apply_chat_template([{'role':'user','content':''}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if not prompt.startswith(plain):raise ValueError('Chat generation header is not append-only')
        header=tuple(self.tokenizer.encode(prompt[len(plain):],add_special_tokens=False))
        old_tokens=[t for m in parent.messages for t in m.token_ids];old=len(old_tokens)
        self._check_length(old+len(user_ids)+len(header)+max_new_tokens)
        stage_id=uuid.uuid4().hex;version_id=uuid.uuid4().hex
        stage=self.control('assemble',version_id=stage_id,spans=[{'version_id':parent_id,'start':0,'end':old}]if old else[],operation={'op':'continue','parent':parent.fingerprint,'user':content,'nonce':version_id})
        try:
            ids=old_tokens+list(user_ids)+list(header)
            if stop is not None and stop.is_set():raise InterruptedError('Cancelled before native decode')
            result=self._generate(ids,stage['salt'],max_new_tokens,temperature,stop=stop)
            if stop is not None and stop.is_set():raise InterruptedError('Cancelled after native decode; no version published')
            generated=result.get('output_ids')
            if not isinstance(generated,list)or not generated:raise RuntimeError('Native decode returned no token IDs')
            if result['_cached_prompt_tokens']<old:raise RuntimeError('Native decode unexpectedly recomputed old context')
            # SGLang has not necessarily forwarded the final generated token.
            # Ask the scheduler which complete prefix exists, and prefill only
            # the missing tail before publishing an immutable fully resident KV.
            complete=ids+generated
            tail=self._generate(complete,stage['salt'])
            if tail.get('_forwarded_prompt_tokens',0)>1:raise RuntimeError('Native final-token materialization lost more than its boundary token')
            native=self._capture(version_id,complete,stage['salt'],stage['operation'])
            answer=self.tokenizer.decode(generated,skip_special_tokens=True)
            messages=list(parent.messages)+[Message(uuid.uuid4().hex,'user',content,user_ids,old,old+len(user_ids),parent.fingerprint),Message(uuid.uuid4().hex,'assistant',answer,header+tuple(generated),old+len(user_ids),len(complete),native['fingerprint'])]
            stats={'prefilled_tokens':result['_forwarded_prompt_tokens']+tail.get('_forwarded_prompt_tokens',0),'reused_tokens':old,'repositioned_tokens':0,'decoded_tokens':len(generated),'native_final_token_prefill':tail.get('_forwarded_prompt_tokens',0),'native_cached_prompt_tokens':result['_cached_prompt_tokens'],'native_scheduler':True}
            native_finish=result.get('meta_info',{}).get('finish_reason')
            finish_type=native_finish.get('type') if isinstance(native_finish,dict) else native_finish
            finish_reason='length' if finish_type=='length' else 'stop' if finish_type in ('stop','matched','eos') else ('length' if len(generated)>=max_new_tokens else 'stop')
            stats.update({'finish_reason':finish_reason,'native_finish_reason':native_finish,'max_new_tokens':max_new_tokens})
            value=self._publish(version_id,messages,native,stats,parent=parent_id,chat=parent.chat_id);value['answer']=answer;value['finish_reason']=finish_reason;return value
        finally:self.control('release',version_id=stage_id)
    def export_snapshot(self,version_id,path):
        from dataclasses import asdict
        version=self.get(version_id)
        return self.control('snapshot_export',version_id=version_id,path=str(path),metadata=asdict(version))
    def restore_snapshot(self,path):
        metadata=self.control('snapshot_restore',path=str(path))
        messages=tuple(Message(**{**m,'token_ids':tuple(m['token_ids'])})for m in metadata['messages'])
        version=Version(**{**metadata,'messages':messages})
        self.versions[version.id]=version
        while len(self.versions)>self.max_versions:
            old,_=self.versions.popitem(last=False);self.control('release',version_id=old)
        return self.inspect(version.id)
    def ordinary_generate(self,data,stop):
        if data.get('model')!=self.model_id:raise ValueError('The model is fixed to '+self.model_id)
        temperature=data.get('temperature',.2)
        if not isinstance(temperature,(int,float)) or not 0<=temperature<=2:raise ValueError('temperature must be 0..2')
        messages=json.loads(json.dumps(data.get('messages')or[]));tools=data.get('tools')or[]
        if not isinstance(tools,list) or len(tools)>32 or any(not isinstance(t,dict) or not isinstance(t.get('function'),dict) or not isinstance(t['function'].get('name'),str) for t in tools):raise ValueError('Invalid tool definitions')
        if not messages or not isinstance(messages,list)or len(messages)>256:raise ValueError('Invalid ordinary messages')
        for m in messages:
            if not isinstance(m,dict):raise ValueError('Invalid ordinary message')
            if m.get('content')is None:m['content']=''
            if m.get('role')not in('system','user','assistant','tool')or not isinstance(m.get('content'),str):raise ValueError('Only text messages are supported')
            for call in m.get('tool_calls')or[]:
                if isinstance(call['function'].get('arguments'),str):call['function']['arguments']=json.loads(call['function']['arguments'])
        ids=self.tokenizer.apply_chat_template(messages,tools=tools or None,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
        limit=data.get('max_tokens',data.get('max_completion_tokens',512))
        if type(limit)is not int or not 1<=limit<=2048:raise ValueError('max_tokens must be 1..2048')
        self._check_length(len(ids)+limit)
        result=self._generate(ids,'akv-ordinary',limit,temperature,stop=stop)
        from ..branching.tool_protocol import ToolParser
        text=self.tokenizer.decode(result['output_ids'],skip_special_tokens=True)
        deltas=ToolParser(t['function']['name']for t in tools).feed(text,final=True)if tools else[{'content':text}]
        usage={'prompt_tokens':len(ids),'completion_tokens':len(result['output_ids']),'total_tokens':len(ids)+len(result['output_ids']),'prompt_tokens_details':{'cached_tokens':result['_cached_prompt_tokens'],'prefilled_tokens':result['_forwarded_prompt_tokens']}}
        return deltas,usage
