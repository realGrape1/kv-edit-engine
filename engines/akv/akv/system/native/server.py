"""Serve AKV branches using only native SGLang model execution and KV pages."""
import argparse
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',default='Qwen/Qwen3-4B');parser.add_argument('--revision',default='1cfa9a7208912126459214e8b04321603b3df60c')
    parser.add_argument('--port',type=int,default=8002);parser.add_argument('--max-tokens',type=int,default=16384)
    parser.add_argument('--validation-file');parser.add_argument('--mem-fraction',type=float,default=.65)
    args=parser.parse_args()
    print(json.dumps({"native_startup":"importing runtime"}),flush=True)
    from transformers import AutoTokenizer
    import sglang as sgl
    from .engine import NativeEngine
    from ..branching.server import create_server
    print(json.dumps({"native_startup":"loading tokenizer"}),flush=True)
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,local_files_only=True)
    print(json.dumps({"native_startup":"starting SGLang scheduler"}),flush=True)
    runtime=sgl.Engine(model_impl='sglang',model_path=args.model,revision=args.revision,tp_size=1,pp_size=1,dp_size=1,
        page_size=1,attention_backend='triton',sampling_backend='pytorch',disable_overlap_schedule=True,disable_cuda_graph=True,
        skip_tokenizer_init=True,dtype='bfloat16',context_length=args.max_tokens,
        mem_fraction_static=args.mem_fraction,max_running_requests=8,log_level='info')
    try:
        engine=NativeEngine(runtime,tokenizer,model_id=args.model,revision=args.revision,max_tokens=args.max_tokens)
        engine.backend_name='akv-native-sglang'
        if args.validation_file:
            from .validation import validate
            result=validate(engine);Path(args.validation_file).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'native_validation_passed':True}),flush=True)
        server=create_server(engine,port=args.port)
        print(json.dumps({'ready':True,'engine':'akv-native-sglang','port':args.port,'model':args.model}),flush=True)
        server.serve_forever()
    finally:runtime.shutdown()

if __name__=='__main__':main()
