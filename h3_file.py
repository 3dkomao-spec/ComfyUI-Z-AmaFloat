# SPDX-License-Identifier: Apache-2.0
# ComfyUI-Z-AmaFloat contributors, 2026. Added or modified for AmaFloat model streaming and scheduling. See NOTICE for upstream credits.
import threading
import torch, mmap, json, os
import warnings
from types import SimpleNamespace
_WARN_LOCK=threading.Lock()
class H3File:
    def __init__(self,path,**kwargs):
        with open(path,'rb') as f:
            n=int.from_bytes(f.read(8),'little')
            if not 0<n<100000000:raise ValueError('Header size')
            self.header=json.loads(f.read(n))
            self.base=f.tell()
            self.meta=self.header.pop('__metadata__')
            self.reader=os.fdopen(os.dup(f.fileno()),"rb",buffering=0)
            self.lock=threading.Lock()
            self.mapping=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
            end=0
            for d in sorted(self.header.values(),key=lambda d:d['data_offsets']):
                s,t=d['data_offsets']
                if s!=end or t<=s:raise ValueError('offsets')
                end=t
            if self.base+end!=len(self.mapping):raise ValueError('file length')
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def keys(self):return self.header.keys()
    def metadata(self):return self.meta
    def get_slice(self,k):
        d=self.header[k]
        return SimpleNamespace(get_shape=lambda:d['shape'],get_dtype=lambda:d['dtype'])
    def get_tensor(self,k):
        d=self.header[k]
        s,t=d['data_offsets']
        dt={'U8':torch.uint8,'BF16':torch.bfloat16,'F32':torch.float32,'F16':torch.float16,'I32':torch.int32,'I64':torch.int64}[d['dtype']]
        with _WARN_LOCK, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"The given buffer is not writable", category=UserWarning)
            result=torch.frombuffer(self.mapping,offset=self.base+s,count=t-s,dtype=torch.uint8).view(dt).reshape(d['shape'])

        if k.startswith("amaf::blocks.") and dt==torch.uint8:
            result._amaf_source=(self,self.base+s,t-s)
        return result if k.startswith("amaf::") else result.clone()

    def copy_to(self, dst, offset, size, digest=None):
        if dst.numel()!=size or dst.dtype!=torch.uint8 or not dst.is_contiguous():
            raise ValueError("Invalid compressed destination")
        cpu=dst.device.type=="cpu"
        tile=32*1024*1024
        if not cpu:
            scratch=torch.empty(min(tile,size),dtype=torch.uint8,device="cpu")
        out=dst.view(-1)
        for pos in range(0,size,tile):
            n=min(size-pos,tile)
            buf=out[pos:pos+n] if cpu else scratch[:n]
            view=memoryview(buf.numpy())
            with self.lock:
                self.reader.seek(offset+pos)
                while view:
                    got=self.reader.readinto(view)
                    if not got:raise EOFError("truncated AmaFloat payload")
                    view=view[got:]
            if digest is not None:
                digest.update(memoryview(buf.numpy()))
            if not cpu:
                out[pos:pos+n].copy_(buf,non_blocking=False)
