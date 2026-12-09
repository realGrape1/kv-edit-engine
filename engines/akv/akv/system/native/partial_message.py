"""Map visible text deletions to immutable source-token spans.

Only whole decoded character groups may be removed. Chat framing and partial
UTF-8 characters are protected. Retained tokens are never retokenized.
"""
from functools import lru_cache


def utf16_length(text):
    return len(text.encode('utf-16-le')) // 2


@lru_cache(maxsize=128)
def deletion_spans(tokenizer, token_ids, content, role):
    if not content:
        return ()
    decode=lambda ids: tokenizer.decode(list(ids),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    raw=decode(token_ids)
    marker='AKV_PARTIAL_BOUNDARY_9f32e'
    template=tokenizer.apply_chat_template([{'role':role,'content':marker}],tokenize=False,add_generation_prompt=False,enable_thinking=False)
    header,separator,footer=template.partition(marker)
    start=-1
    if separator and raw.startswith(header):
        candidate=raw.find(content,len(header))
        while candidate>=0:
            if raw[candidate+len(content):] in (footer,footer.rstrip(), ''):
                start=candidate;break
            candidate=raw.find(content,candidate+1)
    if start<0:
        return ()  # Cannot safely align this tokenizer's visible serialization.
    end=start+len(content)
    boundaries=[]
    # Canonical serializations can use the fast tokenizer's existing offsets.
    # Edited token streams need not retokenize identically; fall back to exact
    # prefix decoding in that case, never invent offsets from a fresh prefill.
    if getattr(tokenizer,'is_fast',False):
        encoded=tokenizer(raw,add_special_tokens=False,return_offsets_mapping=True)
        if tuple(encoded['input_ids'])==token_ids:
            offsets=encoded['offset_mapping']
            boundaries=[(0,0)]
            for i,(_,b) in enumerate(offsets):
                next_start=offsets[i+1][0] if i+1<len(offsets) else len(raw)
                if b<=next_start:boundaries.append((b,i+1))
            boundaries=[(char,index) for char,index in boundaries if start<=char<=end]
    if not boundaries:
        boundaries=_decoded_boundaries(decode,token_ids,raw,start,end)
    result=[]
    for (a,i),(b,j) in zip(boundaries,boundaries[1:]):
        if a<b:
            result.append((utf16_length(raw[start:a]),utf16_length(raw[start:b]),i,j))
    return tuple(result)


def _decoded_boundaries(decode,token_ids,raw,start,end):
    boundaries=[]
    for index in range(len(token_ids)+1):
        prefix=decode(token_ids[:index])
        # Byte-level tokens can end halfway through a Unicode character. Such
        # prefixes decode with a replacement character and are not cut points.
        if raw.startswith(prefix) and start<=len(prefix)<=end:
            if prefix.endswith('\ufffd') and prefix+decode(token_ids[index:])!=raw:
                continue
            boundaries.append((len(prefix),index))
    return boundaries


def trim_message(tokenizer,message,ranges):
    """Return retained source intervals and visible text, or reject atomically."""
    if not isinstance(ranges,list) or not 1<=len(ranges)<=128:
        raise ValueError('Expected 1..128 retained token ranges')
    kept=[];last=0
    for pair in ranges:
        if not isinstance(pair,list) or len(pair)!=2:
            raise ValueError('Invalid retained token range')
        a,b=pair
        if type(a)is not int or type(b)is not int or not last<=a<b<=len(message.token_ids):
            raise ValueError('Retained token ranges must be ordered and disjoint')
        kept.append((a,b));last=b
    removed=[];cursor=0
    for a,b in kept:
        if cursor<a:removed.append((cursor,a))
        cursor=b
    if cursor<len(message.token_ids):removed.append((cursor,len(message.token_ids)))
    spans=deletion_spans(tokenizer,message.token_ids,message.content,message.role)
    deleted=[]
    for a,b in removed:
        covered=a
        for x,y,i,j in spans:
            if i>=a and j<=b:
                if i!=covered:break
                covered=j;deleted.append((x,y))
        if covered!=b:
            raise ValueError('Deletion must follow visible token boundaries and preserve message framing')
    text=message.content.encode('utf-16-le');output=[];cursor=0
    for a,b in deleted:
        output.append(text[cursor*2:a*2]);cursor=b
    output.append(text[cursor*2:])
    return kept,b''.join(output).decode('utf-16-le')
