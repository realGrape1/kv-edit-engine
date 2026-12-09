"""Native SGLang scheduler RPC integration for immutable AKV branches."""
import json
import torch
from .branch_registry import NativeBranchRegistry

def _initialize(scheduler):
    from sglang.srt.layers.attention.context_backend import ContextModelBinding
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams,InsertParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    runner=scheduler.tp_worker.model_runner
    config=runner.model_config.hf_config
    allocator=scheduler.token_to_kv_pool_allocator
    pool=allocator.get_kvcache()
    if scheduler.ps.tp_size!=1 or scheduler.ps.pp_size!=1 or scheduler.ps.dp_size!=1:
        raise ValueError('Native AKV branches initially require TP/PP/DP=1')
    if allocator.page_size!=1 or not isinstance(scheduler.tree_cache,UnifiedRadixCache) or scheduler.tree_cache.disable:
        raise ValueError('Native AKV branches require enabled Python UnifiedRadixCache and page_size=1')
    if scheduler.tree_cache._tree_core_backend!='python':raise ValueError('Native AKV branches require the Python unified radix core')
    if config.model_type not in ('qwen3','qwen2'):raise ValueError('Native AKV branches initially support full-attention Qwen2/Qwen3')
    rope=getattr(config,'rope_parameters',None) or getattr(config,'rope_scaling',None) or {}
    if rope and rope.get('rope_type',rope.get('type','default'))!='default':raise ValueError('Scaled/dynamic RoPE is unsupported')
    if getattr(config,'use_sliding_window',False):raise ValueError('Sliding-window branches are unsupported')
    if scheduler.enable_overlap:raise ValueError('Native branch control currently requires --disable-overlap-schedule')
    if scheduler.spec_algorithm.is_speculative():raise ValueError('Speculative branch execution is unsupported')
    if getattr(scheduler,'enable_lora',False):raise ValueError('LoRA branch execution is unsupported')
    if getattr(scheduler.tree_cache,'cache_controller',None) is not None:raise ValueError('Hierarchical cache branches are unsupported')
    native_class=type(runner.model).__module__+'.'+type(runner.model).__qualname__
    if not native_class.startswith('sglang.srt.models.qwen'):raise ValueError('A native SGLang Qwen implementation is required')
    binding=ContextModelBinding(runner.model,runner.token_to_kv_pool,runner.kv_index_translator, page_size=1)
    if binding.has_swa:raise ValueError('Sliding-window branches are unsupported')
    identity={'native_model_class':native_class,'model':runner.model_config.model_path,'config':config.to_dict(),'dtype':str(pool.dtype) if hasattr(pool,'dtype') else str(binding.layers[0].k_buffer.dtype)}
    registry=NativeBranchRegistry(scheduler.tree_cache,allocator,binding.reposition_existing,lambda:torch.cuda.synchronize(),key_factory=RadixKey,match_params=MatchPrefixParams,insert_params=InsertParams,model_identity=identity)
    registry.model_binding=binding
    scheduler.akv_branch_registry=registry
    return registry

def control(scheduler,payload):
    """Called through Engine's native scheduler RPC socket, never HTTP eval."""
    if not isinstance(payload,str) or len(payload)>1500000:raise ValueError('Invalid native branch control payload')
    data=json.loads(payload)
    if not isinstance(data,dict):raise ValueError('Expected native branch control object')
    if not scheduler.is_fully_idle():raise ValueError('Native branch control requires an idle scheduler boundary; retry after active requests')
    torch.cuda.synchronize()
    registry=getattr(scheduler,'akv_branch_registry',None) or _initialize(scheduler)
    action=data.get('action')
    if action in ('snapshot_export','snapshot_restore'):
        from .branch_snapshot import export_snapshot,restore_snapshot
        if action=='snapshot_export':return export_snapshot(registry,data['path'],data['version_id'],data['metadata'])
        return restore_snapshot(registry,data['path'])
    if action=='info':return {'backend':'akv-native-sglang','model_identity':registry.model_identity,**registry.stats()}
    if action=='capture':return registry.capture(data['version_id'],data['tokens'],data['salt'],data['operation'])
    if action=='assemble':return registry.assemble(data['version_id'],data['spans'],data['operation'])
    if action=='compare':
        source,sm=registry._lookup(data['source_version'])
        target,tm=registry._lookup(data['target_version'])
        a,b,c=data['source_start'],data['source_end'],data['target_start']
        if any(type(x)is not int for x in (a,b,c)) or not 0<=a<b<=len(source.tokens) or not 0<=c<=len(target.tokens)-(b-a):raise ValueError('Invalid native comparison spans')
        binding=registry.model_binding
        si=binding.translator.translate_full_attn_ids(sm.device_indices[a:b]).long()
        ti=binding.translator.translate_full_attn_ids(tm.device_indices[c:c+b-a]).long()
        maximum=0.;values_equal=True;keys_close=True
        # Independent CPU FP32 inverse/forward RoPE reference. This diagnostic
        # reads native pages; it never materializes a model or replacement KV.
        for layer in binding.layers:
            old=layer.k_buffer[si].cpu();actual=layer.k_buffer[ti].cpu();expected=old.float().clone()
            if a!=c:
                half=layer.rotary_dim//2
                oc,os=layer.cos_sin_cache[a:b].float().cpu().chunk(2,-1)
                nc,ns=layer.cos_sin_cache[c:c+b-a].float().cpu().chunk(2,-1)
                oc,os,nc,ns=(v[:,None,:] for v in (oc,os,nc,ns))
                first=old[...,:half].float() if layer.is_neox_style else old[...,:layer.rotary_dim:2].float()
                second=old[...,half:layer.rotary_dim].float() if layer.is_neox_style else old[...,1:layer.rotary_dim:2].float()
                scale=oc*oc+os*os
                x=(first*oc+second*os)/scale;y=(second*oc-first*os)/scale
                left=x*nc-y*ns;right=y*nc+x*ns
                if layer.is_neox_style:expected[...,:half]=left;expected[...,half:layer.rotary_dim]=right
                else:expected[...,:layer.rotary_dim:2]=left;expected[...,1:layer.rotary_dim:2]=right
            expected=expected.to(actual.dtype)
            maximum=max(maximum,float((expected.float()-actual.float()).abs().max()))
            keys_close &= torch.allclose(expected.float(),actual.float(),rtol=.008,atol=.01)
            values_equal &= torch.equal(layer.v_buffer[si],layer.v_buffer[ti])
        return {'keys_match_reference':bool(keys_close),'values_bit_identical':bool(values_equal),'max_key_abs_error':maximum}
    if action=='audit':
        import hashlib
        version,match=registry._lookup(data['version_id'])
        a,b=data.get('start',0),data.get('end',len(version.tokens))
        if type(a)is not int or type(b)is not int or not 0<=a<=b<=len(version.tokens):raise ValueError('Invalid audit range')
        ids=registry.model_binding.translator.translate_full_attn_ids(match.device_indices[a:b]).to(torch.long)
        key_hash,value_hash=hashlib.sha256(),hashlib.sha256()
        for layer in registry.model_binding.layers:
            key_hash.update(layer.k_buffer[ids].contiguous().view(torch.uint8).cpu().numpy().tobytes())
            value_hash.update(layer.v_buffer[ids].contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return {'key_sha256':key_hash.hexdigest(),'value_sha256':value_hash.hexdigest(),'tokens':b-a,**registry.stats()}
    if action=='view':return registry.describe(data['version_id'])
    if action=='release':return registry.release(data['version_id'])
    if action=='clear':registry.clear();return registry.stats()
    raise ValueError('Unknown native branch operation')
