"""Incremental parser for Qwen's native Hermes-style tool calls."""
import json
import uuid

class ToolParser:
    def __init__(self, allowed_names):
        self.allowed = set(allowed_names)
        self.buffer = ''
        self.in_call = False
        self.index = 0
    def feed(self, text, final=False):
        self.buffer += text
        output = []
        while self.buffer:
            marker = '</tool_call>' if self.in_call else '<tool_call>'
            index = self.buffer.find(marker)
            if index >= 0:
                value, self.buffer = self.buffer[:index], self.buffer[index+len(marker):]
                if self.in_call:
                    data = json.loads(value.strip())
                    if not isinstance(data,dict) or data.get('name') not in self.allowed:
                        raise ValueError('Model requested an unavailable tool')
                    args = data.get('arguments', {})
                    if isinstance(args,str):
                        args = json.loads(args)
                    if not isinstance(args,dict):
                        raise ValueError('Tool arguments must be an object')
                    output.append({'tool_calls':[{'index':self.index,'id':'call_'+uuid.uuid4().hex,'type':'function','function':{'name':data['name'],'arguments':json.dumps(args)}}]})
                    self.index += 1
                elif value:
                    output.append({'content':value})
                self.in_call = not self.in_call
                continue
            if self.in_call:
                if len(self.buffer)>300000:
                    raise ValueError('Tool call too large')
                if final:
                    raise ValueError('Incomplete tool call; no tool was executed')
                break
            keep = 0
            if not final:
                for length in range(1, min(len(marker), len(self.buffer)+1)):
                    if self.buffer.endswith(marker[:length]):
                        keep = length
            value = self.buffer[:-keep] if keep else self.buffer
            self.buffer = self.buffer[-keep:] if keep else ''
            if value:
                output.append({'content':value})
            break
        if final and self.in_call:
            raise ValueError('Incomplete tool call; no tool was executed')
        return output
