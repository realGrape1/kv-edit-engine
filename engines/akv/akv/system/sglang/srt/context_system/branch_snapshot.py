"""Portable native KV snapshots: ZIP + JSON + raw tensors, never pickle."""
import hashlib
import json
import os
import uuid
import zipfile
from pathlib import Path
import torch
from .branch_registry import NativeVersion, fingerprint

FORMAT='akv-native-kv-v1'
MAX_BYTES=8*1024**3

def _layout(binding):
    return [{'layer_id':l.layer_id,'shape':list(l.k_buffer.shape[1:]),'dtype':str(l.k_buffer.dtype),'rotary_dim':l.rotary_dim,'is_neox_style':l.is_neox_style} for l in binding.layers]

def export_snapshot(registry,path,version_id,metadata):
    version,match=registry._lookup(version_id)
    binding=registry.model_binding
    ids=binding.translator.translate_full_attn_ids(match.device_indices).long()
    manifest={'format':FORMAT,'model_identity':registry.model_identity,'tokens':list(version.tokens),'salt':version.salt,'fingerprint':version.fingerprint,'version_id':version_id,'layout':_layout(binding),'metadata':metadata,'sha256':{}}
    # The caller supplies an internal tempfile path, never a browser path.
    try:
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
            for index,layer in enumerate(binding.layers):
                for kind,buffer in [('k',layer.k_buffer),('v',layer.v_buffer)]:
                    raw=buffer[ids].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    name=f'{index}.{kind}';manifest['sha256'][name]=hashlib.sha256(raw).hexdigest();archive.writestr(name,raw)
            archive.writestr('manifest.json',json.dumps(manifest,separators=(',',':')))
        if os.path.getsize(path)>MAX_BYTES:raise ValueError('Snapshot exceeds 8 GiB limit')
        return {'bytes':os.path.getsize(path),'version_id':version_id}
    except BaseException:
        Path(path).unlink(missing_ok=True);raise

def restore_snapshot(registry,path):
    binding=registry.model_binding
    allocated=None;adopted=False;node=None;receipt=None
    if os.path.getsize(path)>MAX_BYTES:raise ValueError('Snapshot exceeds 8 GiB limit')
    with zipfile.ZipFile(path) as archive:
        info=archive.getinfo('manifest.json')
        if info.file_size>2_000_000:raise ValueError('Snapshot manifest too large')
        manifest=json.loads(archive.read(info))
        if manifest.get('format')!=FORMAT:raise ValueError('Unsupported KV snapshot format')
        if fingerprint(manifest['model_identity'])!=fingerprint(registry.model_identity):raise ValueError('Snapshot model/configuration does not match this server')
        if manifest['layout']!=_layout(binding):raise ValueError('Snapshot native KV layout does not match this server')
        tokens=registry._tokens(manifest['tokens']);version_id=registry._id(manifest['version_id'])
        salt=manifest['salt'];identity=manifest['fingerprint']
        if not isinstance(identity,str) or len(identity)!=64 or not isinstance(salt,str) or not salt.startswith('akv-native:') or len(salt)!=75:raise ValueError('Invalid snapshot namespace')
        expected={'manifest.json'}|{f'{i}.{k}'for i in range(len(binding.layers))for k in ('k','v')}
        if set(archive.namelist())!=expected or len(archive.namelist())!=len(expected):raise ValueError('Invalid snapshot entries')
        # Validate all sizes/checksums before reserving native pages. No model
        # forward occurs during either validation or restore.
        for i,layer in enumerate(binding.layers):
            size=len(tokens)*layer.k_buffer[0].numel()*layer.k_buffer.element_size()
            for kind in ('k','v'):
                name=f'{i}.{kind}';info=archive.getinfo(name)
                if info.file_size!=size:raise ValueError('Invalid snapshot tensor size')
                raw=archive.read(name)
                if hashlib.sha256(raw).hexdigest()!=manifest['sha256'].get(name):raise ValueError('Snapshot tensor checksum mismatch')
        # Match the exported metadata to the actual physical token sequence.
        metadata=manifest['metadata'];messages=metadata['messages'];cursor=0
        if metadata['id']!=version_id or metadata['fingerprint']!=identity:raise ValueError('Invalid snapshot version metadata')
        if len(messages)>128:raise ValueError('Too many snapshot messages')
        for message in messages:
            if message['start']!=cursor or message['end']!=cursor+len(message['token_ids']) or list(tokens[cursor:message['end']])!=message['token_ids']:raise ValueError('Snapshot message spans do not match KV tokens')
            cursor=message['end']
        if cursor!=len(tokens):raise ValueError('Incomplete snapshot message spans')
        if version_id in registry.versions:
            existing,_=registry._lookup(version_id)
            if existing.fingerprint!=identity or existing.tokens!=tokens:raise ValueError('Snapshot version conflicts with resident KV')
            return metadata
        # Restores get a fresh private namespace to avoid aliasing any stale or
        # partially published radix entry. Preserve conditioning in metadata.
        salt='akv-native:'+fingerprint({'snapshot':identity,'restore':uuid.uuid4().hex,'model':registry.model_identity})
        try:
            registry._room(len(tokens))
            if tokens:
                registry.allocator.evict_to_free_tokens(registry.tree,len(tokens))
                allocated=registry.allocator.alloc(len(tokens))
                if allocated is None:raise MemoryError('Native KV allocator cannot admit saved chat')
                ids=binding.translator.translate_full_attn_ids(allocated).long()
                for i,layer in enumerate(binding.layers):
                    for kind,buffer in [('k',layer.k_buffer),('v',layer.v_buffer)]:
                        raw=bytearray(archive.read(f'{i}.{kind}'))
                        value=torch.frombuffer(raw,dtype=buffer.dtype).reshape((len(tokens),*buffer.shape[1:]))
                        buffer[ids]=value.to(buffer.device)
                registry.synchronize()
                try:
                    registry.tree.insert(registry.insert_params(key=registry._key(tokens,salt),value=allocated.long(),chunked=True))
                except BaseException:
                    owned=len(registry._match(tokens,salt).device_indices)
                    if owned:adopted=True;registry.allocator.free(allocated[owned:])
                    raise
                adopted=True
                match=registry._match(tokens,salt)
                if len(match.device_indices)!=len(tokens):raise RuntimeError('Incomplete snapshot publication')
                node=match.last_device_node;receipt=registry.tree.inc_lock_ref(node).to_dec_params()
            registry.versions[version_id]=NativeVersion(version_id,tokens,salt,identity,node,receipt)
            registry.pinned_tokens+=len(tokens)
            return metadata
        except BaseException:
            if allocated is not None and not adopted:registry.synchronize();registry.allocator.free(allocated)
            if node is not None:registry.tree.dec_lock_ref(node,receipt)
            raise
