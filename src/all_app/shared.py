"""Bounded latest-frame fan-out with leases protecting zero-copy model inputs."""
import ctypes
import numpy as np
from .configuration import MODEL_TYPES

class SharedFrames:
    def __init__(self,ctx,width,height,preview_width,slots,consumers=None):
        if slots<2:raise ValueError('At least two shared slots are required')
        self.width,self.height,self.slots=width,height,slots
        self.pw=max(2,min(preview_width,width)//2*2);self.ph=max(2,int(height*self.pw/width)//2*2)
        self.layout=[('bgr',(height,width,3),np.uint8),('preview',(self.ph,self.pw,3),np.uint8),('tensor',(3,640,640),np.float32)]
        self.offsets={};offset=0
        for key,shape,dtype in self.layout:
            offset=(offset+63)//64*64
            self.offsets[key]=offset;offset+=int(np.prod(shape))*np.dtype(dtype).itemsize
        self.slot_bytes=(offset+63)//64*64
        self.data=ctx.RawArray(ctypes.c_uint8,self.slot_bytes*slots)
        self.metadata=ctx.RawArray(ctypes.c_double,slots*9)
        self.lock=ctx.Lock()
        # -1 reserves a slot for its producer; nonnegative values count readers.
        self.refs=ctx.RawArray(ctypes.c_int,slots)
        self.latest=ctx.RawValue(ctypes.c_longlong,-1)
        self.latest_index=ctx.RawValue(ctypes.c_int,-1)
        self.skipped_publish=ctx.RawValue(ctypes.c_longlong,0)
        if not consumers:
            consumers=['yolov8n','yolov8s','mediapi']
        self.consumers=tuple(consumers)
        if not self.consumers or len(set(self.consumers)) != len(self.consumers):
            raise ValueError('Shared frame consumers must be non-empty and unique')
        self.events={k:ctx.Event() for k in self.consumers}
        self.capture_count=ctx.Value('q',0);self.prepared_count=ctx.Value('q',0)

    def arrays(self,index):
        return {key:np.ndarray(shape,dtype=dtype,buffer=self.data,offset=index*self.slot_bytes+self.offsets[key]) for key,shape,dtype in self.layout}

    def meta(self,index):
        return np.frombuffer(self.metadata,np.float64).reshape(self.slots,9)[index]

    def reserve(self,seq):
        with self.lock:
            if seq<=self.latest.value:raise ValueError('Capture sequence must increase')
            index=next((i for i in range(self.slots) if i!=self.latest_index.value and self.refs[i]==0),None)
            if index is None:
                self.skipped_publish.value+=1
                return None
            self.refs[index]=-1
        return {'index':index,'sequence':seq,'arrays':self.arrays(index)}

    def abort(self,slot):
        with self.lock:
            if self.refs[slot['index']]==-1:self.refs[slot['index']]=0

    def commit(self,slot,captured,pts,scale,px,py,gpu_ms):
        index,seq=slot['index'],slot['sequence']
        self.meta(index)[:]=[seq,captured,pts,scale,px,py,gpu_ms,self.width,self.height]
        with self.lock:
            if self.refs[index]!=-1 or seq<=self.latest.value:
                raise ValueError('Invalid writer reservation or sequence')
            self.refs[index]=0;self.latest_index.value=index;self.latest.value=seq
        with self.prepared_count.get_lock():self.prepared_count.value+=1
        for event in self.events.values():event.set()
        return True

    def publish(self,seq,bgr,preview,tensor,captured,pts,scale,px,py,gpu_ms):
        slot=self.reserve(seq)
        if slot is None:return False
        try:
            for key,value in [('bgr',bgr),('preview',preview),('tensor',tensor)]:
                np.copyto(slot['arrays'][key],value)
            return self.commit(slot,captured,pts,scale,px,py,gpu_ms)
        except BaseException:
            self.abort(slot)
            raise

    def consume(self,name,last,stop,timeout=.2,copy_preview=True):
        event=self.events[name]
        while not stop.is_set():
            with self.lock:
                seq=self.latest.value
                if seq>last:
                    index=self.latest_index.value
                    if index<0 or self.refs[index]<0:
                        raise RuntimeError('Published slot is not readable')
                    self.refs[index]+=1
                    meta=self.meta(index).copy()
                    if int(meta[0])!=seq:
                        self.refs[index]-=1
                        raise RuntimeError('Published slot metadata disagrees with sequence')
                else:index=None
            if index is None:
                event.wait(timeout);event.clear();continue
            packet={'meta':meta,'_lease':(index,seq)}
            try:
                arrays=self.arrays(index)
                key='bgr' if MODEL_TYPES[name]=='mediapi' else 'tensor'
                borrowed=arrays[key].view()
                borrowed.setflags(write=False)
                packet[key]=borrowed
                # Each UI owns its copy: n/s may consume the same slot and
                # must never draw boxes into shared producer/consumer storage.
                packet['preview']=arrays['preview'].copy() if copy_preview else None
                return packet
            except BaseException:
                self.release(packet)
                raise
        return None

    def release(self,packet):
        lease=packet.pop('_lease',None)
        if lease is None:return
        index,seq=lease
        with self.lock:
            if not 0<=index<self.slots or self.refs[index]<=0:
                raise RuntimeError('Invalid or already released frame lease')
            if int(self.meta(index)[0])!=seq:
                raise RuntimeError('Leased shared frame was overwritten')
            self.refs[index]-=1
        # Remove borrowed references; the independent preview/meta remain safe.
        packet.pop('tensor',None);packet.pop('bgr',None)
