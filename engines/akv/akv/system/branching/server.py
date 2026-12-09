"""Loopback AKV experimental branch server; serialized execution on one GPU."""
from __future__ import annotations
import argparse
import json
import select
import socket
import threading
import time
import uuid
import tempfile
import os
import shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import torch
from .engine import BranchEngine
from .cache import CacheGone
from .tool_protocol import ToolParser

class Disconnected:
    def __init__(self,connection):self.connection=connection;self.deadline=time.monotonic()+290
    def is_set(self):
        if time.monotonic()>self.deadline:return True
        try:
            readable,_,_=select.select([self.connection],[],[],0)
            return bool(readable) and self.connection.recv(1,socket.MSG_PEEK|socket.MSG_DONTWAIT)==b''
        except (OSError,ValueError):return True

def create_server(engine,host='127.0.0.1',port=8000):
    lock=threading.Lock();started=time.time();engine_id=uuid.uuid4().hex
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def reply(self,status,data):
            raw=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path in ('/health','/v1/cache/health'):
                return self.reply(200,{'ready':True,'engine':getattr(engine,'backend_name','akv-branch-reference'),'engine_id':engine_id,'model':engine.model_id,'revision':engine.revision,'supports_tools':True,'supports_cache_branches':True,'supports_partial_deletion':hasattr(engine,'partial_deletion'),'supports_reconstruction_comparison':hasattr(engine,'edit_with_comparison'),'max_context_tokens':engine.max_tokens,'resident_kv_bytes':None if hasattr(engine,'ordinary_generate') else engine.resident_bytes,'kv_storage':'sglang-native-page-pool' if hasattr(engine,'ordinary_generate') else 'transformers-reference','uptime_seconds':int(time.time()-started)})
            if self.path=='/v1/models':return self.reply(200,{'object':'list','data':[{'id':engine.model_id,'object':'model','owned_by':'course-gpu','supports_tools':True,'supports_cache_branches':True}]})
            if self.path.startswith('/v1/cache/versions/'):
                if not lock.acquire(blocking=False):return self.reply(429,{'error':{'message':'GPU engine is busy; retry shortly'}})
                try:return self.reply(200,engine.inspect(self.path.rsplit('/',1)[-1]))
                except CacheGone as error:return self.reply(410,{'error':{'message':str(error)}})
                finally:lock.release()
            self.reply(404,{'error':{'message':'Not found'}})
        def do_POST(self):
            if self.path not in ('/v1/cache/create','/v1/cache/branch','/v1/cache/continue','/v1/chat/completions','/v1/cache/snapshot/export','/v1/cache/snapshot/restore'):
                return self.reply(404,{'error':{'message':'Not found'}})
            if not lock.acquire(blocking=False):return self.reply(429,{'error':{'message':'The single GPU is busy. Retry after the current request.'}})
            try:
                if self.path.startswith('/v1/cache/snapshot/'):
                    if not hasattr(engine,'export_snapshot'):raise ValueError('Snapshots require the native SGLang backend')
                    with tempfile.TemporaryDirectory(prefix='akv-snapshot-') as directory:
                        path=os.path.join(directory,'snapshot.akv')
                        size=int(self.headers.get('Content-Length','0'))
                        if self.path.endswith('/restore'):
                            if not 0<size<=8*1024**3:raise ValueError('Snapshot must be between 1 byte and 8 GiB')
                            remaining=size
                            with open(path,'wb')as target:
                                while remaining:
                                    chunk=self.rfile.read(min(1024*1024,remaining))
                                    if not chunk:raise ValueError('Interrupted snapshot upload')
                                    target.write(chunk);remaining-=len(chunk)
                            result=engine.restore_snapshot(path);result['engine_id']=engine_id
                            return self.reply(200,result)
                        if not 0<size<=1024:raise ValueError('Invalid snapshot export request')
                        data=json.loads(self.rfile.read(size));engine.export_snapshot(data['version_id'],path)
                        self.send_response(200);self.send_header('Content-Type','application/octet-stream');self.send_header('Content-Length',str(os.path.getsize(path)));self.end_headers()
                        with open(path,'rb')as source:shutil.copyfileobj(source,self.wfile,1024*1024)
                        return
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1000000:raise ValueError('Request body must be 1..1000000 bytes')
                data=json.loads(self.rfile.read(size));stop=Disconnected(self.connection)
                if not isinstance(data,dict):raise ValueError('Expected a JSON object')
                if self.path=='/v1/cache/create':result=engine.create(data.get('messages',[]))
                elif self.path=='/v1/cache/branch':
                    compare=data.get('compare_reconstruction',False)
                    if type(compare)is not bool:raise ValueError('compare_reconstruction must be boolean')
                    if compare:
                        if not hasattr(engine,'edit_with_comparison'):raise ValueError('This engine does not support fresh reconstruction comparison')
                        result=engine.edit_with_comparison(data['version_id'],data['selection'])
                    else:result=engine.edit(data['version_id'],data['selection'])
                elif self.path=='/v1/cache/continue':result=engine.continue_chat(data['version_id'],data['content'],max_new_tokens=data.get('max_new_tokens',256),temperature=data.get('temperature',0.0),stop=stop)
                else:return self.ordinary(data,stop)
                result['engine_id']=engine_id
                self.reply(200,result)
            except CacheGone as error:self.reply(410,{'error':{'message':str(error)}})
            except (ValueError,KeyError,TypeError) as error:self.reply(400,{'error':{'message':str(error)}})
            except InterruptedError:self.close_connection=True
            except (BrokenPipeError,ConnectionResetError):self.close_connection=True
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache();self.reply(507,{'error':{'message':'GPU memory budget exceeded; reduce context or retained versions'}})
            except Exception as error:
                print('Request failure:',repr(error),flush=True)
                self.reply(500,{'error':{'message':'Engine error; inspect GPU service log'}})
            finally:lock.release()
        @torch.inference_mode()
        def ordinary(self,data,stop):
            if hasattr(engine,'ordinary_generate'):
                deltas,usage=engine.ordinary_generate(data,stop)
                request_id='chatcmpl-'+uuid.uuid4().hex
                if data.get('stream'):
                    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Connection','close');self.end_headers();self.close_connection=True
                    for delta in deltas:
                        chunk={'id':request_id,'object':'chat.completion.chunk','model':engine.model_id,'choices':[{'index':0,'delta':delta,'finish_reason':None}]}
                        self.wfile.write(('data: '+json.dumps(chunk)+'\n\n').encode())
                    self.wfile.write(('data: '+json.dumps({'id':request_id,'choices':[],'usage':usage})+'\n\ndata: [DONE]\n\n').encode());self.wfile.flush()
                else:
                    message={'role':'assistant','content':''.join(d.get('content','')for d in deltas)}
                    calls=[{k:v for k,v in c.items()if k!='index'}for d in deltas for c in d.get('tool_calls',[])]
                    if calls:message['tool_calls']=calls
                    self.reply(200,{'id':request_id,'object':'chat.completion','model':engine.model_id,'choices':[{'index':0,'message':message,'finish_reason':'tool_calls'if calls else'stop'}],'usage':usage})
                return
            if data.get('model')!=engine.model_id:raise ValueError('The model is fixed to '+engine.model_id)
            messages=data.get('messages');tools=data.get('tools') or []
            if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or m.get('role') not in ('system','user','assistant','tool') for m in messages):raise ValueError('Invalid text chat messages')
            if not isinstance(tools,list) or len(tools)>32:raise ValueError('Invalid tool definitions')
            messages=json.loads(json.dumps(messages))
            for message in messages:
                if message.get('content') is None:message['content']=''
                if not isinstance(message.get('content'),str):raise ValueError('Only text message content is supported')
                for call in message.get('tool_calls') or []:
                    arguments=call['function'].get('arguments',{})
                    if isinstance(arguments,str):call['function']['arguments']=json.loads(arguments)
            ids=engine.tokenizer.apply_chat_template(messages,tools=tools or None,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)
            limit=data.get('max_tokens',data.get('max_completion_tokens',512))
            if type(limit) is not int or not 1<=limit<=2048:raise ValueError('max_tokens must be 1..2048')
            engine._check_length(len(ids)+limit)
            temperature=data.get('temperature',0.2)
            if not isinstance(temperature,(int,float)) or not 0<=temperature<=2:raise ValueError('Invalid temperature')
            snapshot=engine.materializer.empty();logits=engine._prefill(snapshot,ids);generated=[]
            eos=engine.tokenizer.eos_token_id;stops=set(eos if isinstance(eos,list) else [eos])
            for _ in range(limit):
                if stop.is_set():raise InterruptedError()
                token=int(torch.argmax(logits)) if temperature==0 else int(torch.multinomial(torch.softmax(logits/temperature,-1),1))
                generated.append(token);logits=engine.materializer.extend(snapshot,[token]);engine.total_decoded+=1
                if token in stops:break
            text=engine.tokenizer.decode(generated,skip_special_tokens=True)
            deltas=ToolParser(t['function']['name'] for t in tools).feed(text,final=True) if tools else [{'content':text}]
            usage={'prompt_tokens':len(ids),'completion_tokens':len(generated),'total_tokens':len(ids)+len(generated),'prompt_tokens_details':{'cached_tokens':0,'reused_tokens':0,'repos_tokens':0,'prefilled_tokens':len(ids)}}
            request_id='chatcmpl-'+uuid.uuid4().hex
            if data.get('stream'):
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers();self.close_connection=True
                for delta in deltas:
                    chunk={'id':request_id,'object':'chat.completion.chunk','model':engine.model_id,'choices':[{'index':0,'delta':delta,'finish_reason':None}]}
                    self.wfile.write(('data: '+json.dumps(chunk)+'\n\n').encode())
                final={'id':request_id,'choices':[],'usage':usage};self.wfile.write(('data: '+json.dumps(final)+'\n\ndata: [DONE]\n\n').encode());self.wfile.flush()
            else:
                message={'role':'assistant','content':''.join(d.get('content','') for d in deltas)}
                calls=[call for delta in deltas for call in delta.get('tool_calls',[])]
                if calls:message['tool_calls']=[{k:v for k,v in c.items() if k!='index'} for c in calls]
                self.reply(200,{'id':request_id,'object':'chat.completion','model':engine.model_id,'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if calls else 'stop'}],'usage':usage})
    return ThreadingHTTPServer((host,port),Handler)

def main():
    from transformers import AutoModelForCausalLM,AutoTokenizer
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='Qwen/Qwen3-4B');parser.add_argument('--revision',default='1cfa9a7208912126459214e8b04321603b3df60c')
    parser.add_argument('--validation-file');parser.add_argument('--port',type=int,default=8000);parser.add_argument('--max-tokens',type=int,default=16384);parser.add_argument('--cache-mib',type=int,default=1024)
    args=parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Launch inside an allocation with exactly one CUDA GPU')
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    engine=BranchEngine(model,tokenizer,model_id=args.model,revision=args.revision,max_tokens=args.max_tokens,max_cache_bytes=args.cache_mib*1024**2)
    if args.validation_file:
        from pathlib import Path
        from .validation import validate
        result=validate(engine);Path(args.validation_file).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'validation_passed':result['passed']}),flush=True)
    server=create_server(engine,port=args.port)
    print(json.dumps({'ready':True,'engine':'akv-branch-reference','gpu':torch.cuda.get_device_name(),'model':args.model,'port':args.port}),flush=True)
    server.serve_forever()

if __name__=='__main__':main()
