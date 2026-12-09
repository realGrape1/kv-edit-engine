"""Versioned AKV cache edits. All published snapshots are immutable."""
from __future__ import annotations
import hashlib
import json
import uuid
from collections import OrderedDict
from dataclasses import dataclass, asdict
import torch
from .cache import KVMaterializer, OperationRadix, CacheGone

def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True)
class Message:
    id: str
    role: str
    content: str
    token_ids: tuple[int,...]
    start: int
    end: int
    conditioning: str

@dataclass(frozen=True)
class Version:
    id: str
    chat_id: str
    parent_id: str|None
    messages: tuple[Message,...]
    program: tuple[dict,...]
    fingerprint: str
    stats: dict

class BranchEngine:
    def __init__(self,model,tokenizer,*,model_id='Qwen/Qwen3-4B',revision='',max_tokens=8192,max_cache_bytes=1024**3,max_versions=128):
        self.model,self.tokenizer=model,tokenizer
        self.model_id,self.revision=model_id,revision
        self.max_tokens,self.max_cache_bytes,self.max_versions=max_tokens,max_cache_bytes,max_versions
        self.materializer=KVMaterializer(model)
        self.radix=OperationRadix(max_versions)
        self.versions=OrderedDict();self.resident=OrderedDict();self.resident_bytes=0
        self.model_fingerprint=identity({'model':model_id,'revision':revision,'config':model.config.to_dict(),'dtype':str(model.dtype)})
        self.total_prefilled=0;self.total_decoded=0
    def _validate_message(self,value):
        if not isinstance(value,dict) or value.get('role') not in ('system','user','assistant') or not isinstance(value.get('content'),str):
            raise ValueError('Messages require a text content and system/user/assistant role')
        if len(value['content'])>64000:raise ValueError('Message exceeds 64000 characters')
        return {'role':value['role'],'content':value['content']}
    def _tokens(self,message):
        return tuple(self.tokenizer.apply_chat_template([message],tokenize=True,return_dict=False,add_generation_prompt=False,enable_thinking=False))
    def _check_length(self,count):
        if count>self.max_tokens:raise ValueError(f'Cache exceeds {self.max_tokens} tokens')
    def get(self,version_id):
        if version_id not in self.versions:raise CacheGone('Cache version is absent or expired. Start a new cache-backed chat.')
        return self.versions[version_id]
    def _snapshot(self,version_id):
        self.get(version_id)
        if version_id not in self.resident:raise CacheGone('This version’s KV was evicted. Its transcript can be inspected, but cannot be reused. Start a fresh cache-backed chat.')
        self.resident.move_to_end(version_id)
        return self.resident[version_id]
    def inspect(self,version_id):
        version=self.get(version_id)
        return {'version_id':version.id,'chat_id':version.chat_id,'parent_id':version.parent_id,
                'messages':[{'id':m.id,'role':m.role,'content':m.content,'tokens':m.end-m.start,'conditioning':m.conditioning} for m in version.messages],
                'resident':version.id in self.resident,'tokens':sum(m.end-m.start for m in version.messages),
                'stats':version.stats,'history_fingerprint':version.fingerprint,
                'semantics':'context-preserving KV edit; not equivalent to fresh prefill'}
    def _prefill(self,snapshot,ids):
        logits=None
        for start in range(0,len(ids),256):
            chunk=list(ids[start:start+256]);logits=self.materializer.extend(snapshot,chunk)
            self.total_prefilled+=len(chunk)
        return logits
    def _store(self,snapshot,messages,program,stats,*,parent=None,chat_id=None):
        if snapshot.bytes>self.max_cache_bytes:raise ValueError('Version exceeds the resident KV memory budget')
        version=Version(uuid.uuid4().hex,chat_id or uuid.uuid4().hex,parent,tuple(messages),tuple(program),identity({'model':self.model_fingerprint,'program':program}),dict(stats))
        self.versions[version.id]=version
        self.resident[version.id]=snapshot;self.resident_bytes+=snapshot.bytes
        ids=[t for message in messages for t in message.token_ids]
        if ids:self.radix.insert(version.id,self.materializer.key(ids,program))
        while self.resident_bytes>self.max_cache_bytes:
            old,snap=self.resident.popitem(last=False);self.resident_bytes-=snap.bytes;self.radix.remove(old)
        while len(self.versions)>self.max_versions:
            old,_=self.versions.popitem(last=False)
            snap=self.resident.pop(old,None)
            if snap is not None:self.resident_bytes-=snap.bytes
            self.radix.remove(old)
        return self.inspect(version.id)
    def create(self,messages):
        if not isinstance(messages,list) or len(messages)>128:raise ValueError('Expected at most 128 messages')
        clean=[self._validate_message(m) for m in messages]
        chunks=[self._tokens(m) for m in clean];count=sum(map(len,chunks));self._check_length(count)
        program=({'op':'branch','model':self.model_fingerprint,'messages':clean},)
        ids=[x for c in chunks for x in c]
        hit=self.radix.find(self.materializer.key(ids,program)) if ids else None
        snapshot=self._snapshot(hit) if hit in self.resident else self.materializer.empty()
        cached=count if hit in self.resident else 0
        if not cached:self._prefill(snapshot,ids)
        spans=[];cursor=0
        for m,chunk in zip(clean,chunks):
            spans.append(Message(uuid.uuid4().hex,m['role'],m['content'],chunk,cursor,cursor+len(chunk),identity({'root':program,'prefix':cursor})));cursor+=len(chunk)
        return self._store(snapshot,spans,program,{'prefilled_tokens':count-cached,'reused_tokens':cached,'repositioned_tokens':0,'decoded_tokens':0,'operation_cache_hit':bool(cached)})
    def edit(self,parent_id,selection):
        parent=self.get(parent_id)
        if not isinstance(selection,list) or len(selection)>128:raise ValueError('Expected at most 128 selected messages')
        # Complete validation before allocating KV or publishing any state.
        prepared=[];seen=set();count=0;sources=[];new_messages=[]
        for value in selection:
            if isinstance(value,dict) and 'token_ranges' in value:raise ValueError('Partial deletion requires the native SGLang backend')
            if not isinstance(value,dict):raise ValueError('Invalid selected message')
            if 'source_version' in value:
                source=self.get(value['source_version']);snapshot=self._snapshot(source.id)
                message=next((m for m in source.messages if m.id==value.get('message_id')),None)
                if message is None:raise ValueError('Message does not belong to source version')
                if message.id in seen:raise ValueError('Duplicate message reference; choose each message once')
                seen.add(message.id);prepared.append(('cached',message,snapshot,source.id));sources.append({'version':source.id,'fingerprint':source.fingerprint,'message':message.id})
                count+=len(message.token_ids)
            else:
                clean=self._validate_message(value);chunk=self._tokens(clean)
                prepared.append(('new',clean,chunk,None));new_messages.append(clean);count+=len(chunk)
        self._check_length(count)
        selected_ids=[p[1].id for p in prepared if p[0]=='cached']
        omitted=[m.id for m in parent.messages if m.id not in selected_ids]
        imported=[s for s in sources if s['version']!=parent_id]
        program=[{'op':'branch','model':self.model_fingerprint,'parent':parent.fingerprint}]
        if omitted:program.append({'op':'drop','messages':omitted})
        if imported:program.append({'op':'import','sources':imported})
        if new_messages:program.append({'op':'insert','messages':new_messages})
        program.append({'op':'permute','selection':[{'source':p[3],'message':p[1].id} if p[0]=='cached' else {'new':p[1]} for p in prepared]})
        program.append({'op':'repos','positions':'contiguous','tokens':count})
        all_ids=[t for p in prepared for t in (p[1].token_ids if p[0]=='cached' else p[2])]
        hit=self.radix.find(self.materializer.key(all_ids,program)) if all_ids else None
        stats={'prefilled_tokens':0,'reused_tokens':0,'repositioned_tokens':0,'decoded_tokens':0,'operation_cache_hit':bool(hit)}
        pieces=[];spans=[];cursor=0
        for kind,message,source,source_id in prepared:
            if kind=='cached':
                chunk=message.token_ids
                spans.append(Message(message.id,message.role,message.content,chunk,cursor,cursor+len(chunk),message.conditioning))
                stats['reused_tokens']+=len(chunk)
                stats['repositioned_tokens']+=sum(a!=b for a,b in zip(source.positions[message.start:message.end],range(cursor,cursor+len(chunk))))
                pieces.append((source,message.start,message.end))
            else:
                chunk=source
                # Fresh inserted text sees only the selected left context. The old
                # right-hand suffix is reused unchanged after this computation.
                left,_=self.materializer.gather(pieces)
                if not hit:self._prefill(left,chunk)
                else:
                    # The identical operation already owns the inserted KV.
                    left=self._snapshot(hit)
                prefix=cursor
                condition=identity({'program':program,'left':[(m.id,m.conditioning) for m in spans],'position':prefix})
                spans.append(Message(uuid.uuid4().hex,message['role'],message['content'],chunk,prefix,prefix+len(chunk),condition))
                pieces=[(left,0,prefix+len(chunk))]
                stats['prefilled_tokens']+=0 if hit else len(chunk)
            cursor+=len(chunk)
        if hit:
            result=self._snapshot(hit);stats['reused_tokens']=count
        else:result,_=self.materializer.gather(pieces)
        return self._store(result,spans,program,stats,parent=parent_id)
    @torch.inference_mode()
    def continue_chat(self,parent_id,content,*,max_new_tokens=256,temperature=0.0,stop=None):
        parent=self.get(parent_id);source=self._snapshot(parent_id)
        clean=self._validate_message({'role':'user','content':content})
        if not isinstance(max_new_tokens,int) or isinstance(max_new_tokens,bool) or not 1<=max_new_tokens<=1024:raise ValueError('max_new_tokens must be 1..1024')
        if not isinstance(temperature,(int,float)) or not 0<=temperature<=2:raise ValueError('temperature must be 0..2')
        user_ids=self._tokens(clean)
        # Only the assistant generation header is tokenized from a native template;
        # existing messages remain their frozen token spans and cached states.
        empty=[{'role':'user','content':''}]
        plain=self.tokenizer.apply_chat_template(empty,tokenize=False,add_generation_prompt=False,enable_thinking=False)
        prompt=self.tokenizer.apply_chat_template(empty,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if not prompt.startswith(plain):raise ValueError('Tokenizer generation header is not append-only')
        header=tuple(self.tokenizer.encode(prompt[len(plain):],add_special_tokens=False))
        initial=len(source.positions)
        self._check_length(initial+len(user_ids)+len(header)+max_new_tokens)
        work,_=self.materializer.gather([(source,0,initial)] if initial else [])
        self._prefill(work,user_ids);logits=self._prefill(work,header)
        generated=[]
        eos=self.tokenizer.eos_token_id
        stops=set(eos if isinstance(eos,list) else [eos])
        for _ in range(max_new_tokens):
            if stop is not None and stop.is_set():raise InterruptedError('Generation cancelled')
            token=int(torch.argmax(logits)) if temperature==0 else int(torch.multinomial(torch.softmax(logits/temperature,-1),1))
            generated.append(token);logits=self.materializer.extend(work,[token]);self.total_decoded+=1
            if token in stops:break
        answer=self.tokenizer.decode(generated,skip_special_tokens=True)
        spans=list(parent.messages)
        context=parent.fingerprint
        spans.append(Message(uuid.uuid4().hex,'user',content,user_ids,initial,initial+len(user_ids),context))
        start=initial+len(user_ids);reply_ids=header+tuple(generated)
        spans.append(Message(uuid.uuid4().hex,'assistant',answer,reply_ids,start,start+len(reply_ids),identity({'parent':context,'user':content})))
        program=({'op':'branch','model':self.model_fingerprint,'parent':parent.fingerprint}, {'op':'append','user':content,'generated_ids':generated})
        stats={'prefilled_tokens':len(user_ids)+len(header),'reused_tokens':initial,'repositioned_tokens':0,'decoded_tokens':len(generated),'operation_cache_hit':False}
        result=self._store(work,spans,program,stats,parent=parent_id,chat_id=parent.chat_id)
        result['answer']=answer
        return result
