import argparse
import concurrent.futures
import ctypes
import json
import math
import pathlib
import struct
import threading
import time
import numpy as np
import torch
from torch import nn
import warnings

KING_BUCKETS,PLANES,HIDDEN,L2,L3,OUTPUTS=32,768,1024,32,32,8
QA,QB,SCALE,TEACHER_SCALE=255,64,400,380.0
MAGIC=b"AEGISN13"
MIXED_UNIT=1024
MIXED_SCALE=4096
INPUTS=32+128
HINTS=OUTPUTS*(L2+1)
WIDTH=INPUTS+HINTS*2
MATERIAL=534.0,781.0,825.0,1276.0,2538.0,0.0,0.0,0.0
PIECE=208.0,781.0,825.0,1276.0,2538.0,0.0
STRIDES=4,10,8,8,10

def reach_table():
    rows=np.full((10,64,10,64),-1,dtype=np.int64)
    total=0
    slide={2:[(1,1),(1,-1),(-1,1),(-1,-1)],3:[(1,0),(-1,0),(0,1),(0,-1)]}
    slide[4]=slide[2]+slide[3]
    for piece in range(10):
        kind=piece%5
        for origin in range(64):
            f,r=origin&7,origin>>3
            if kind==0:targets=[(f+d,r+(1 if piece<5 else -1)) for d in (-1,1)] if 0<r<7 else []
            elif kind==1:targets=[(f+a,r+b) for a,b in ((1,2),(2,1),(2,-1),(1,-2),(-1,-2),(-2,-1),(-2,1),(-1,2))]
            else:targets=[(f+a*n,r+b*n) for a,b in slide[kind] for n in range(1,8)]
            victims=[v for v in range(10) if (v%5 in (1,3) if kind==0 else not (kind in (2,3) and v%5==4))]
            for target in sorted(y*8+x for x,y in targets if 0<=x<8 and 0<=y<8):
                rows[piece,origin,victims,target]=total+np.arange(STRIDES[kind])
                total+=STRIDES[kind]
    for origin in range(8,56):
        for target in range(origin+1,56):
            if abs(origin%8-target%8)<=1:
                for piece in (0,5):
                    for victim in (0,5):rows[piece,origin,victim,target]=total+(piece//5)*2+victim//5
                total+=4
    return rows,total

LINK_ROWS,LINKS=reach_table()
LOSS_SCALE=65536.0
PSQT_UNIT=8.0
SQUARE_SCALE=4096
warnings.filterwarnings("ignore",message="Sparse")
RECORD=np.dtype([("occupancy","<u8"),("pieces","u1",(16,)),("score","<i2"),("result","u1"),("kind","u1"),("rule50","u1"),("ply","u1"),("group","<u2")])
BUCKET_MAP=[r*4+min(f,7-f) for r in range(8) for f in range(8)]

def fnv(data):
    words=np.frombuffer(data,dtype="<u8")
    h=14695981039346656037
    lanes=np.array([(h+i*0x9e3779b97f4a7c15)&0xffffffffffffffff for i in range(1024)],dtype=np.uint64)
    padded=np.zeros((len(words)+1023)//1024*1024,dtype=np.uint64)
    padded[:len(words)]=words
    with np.errstate(over="ignore"):
        for row in padded.reshape(-1,1024):lanes=(lanes^row)*np.uint64(1099511628211)
        for lane in lanes:h=((h^int(lane))*1099511628211)&0xffffffffffffffff
    return h

class Corpus:
    CHUNK=1<<18

    def __init__(self,paths,device,capacity,holdout,fixed,seed,label):
        self.label=label
        self.paths=[pathlib.Path(p) for p in paths]
        self.device=device
        self.holdout=0 if fixed else holdout
        self.random=np.random.default_rng(seed)
        validation=[]
        if not fixed:
            for path in self.paths:
                size=path.stat().st_size//32
                validation.append(torch.from_numpy(np.fromfile(path,dtype=np.uint8,offset=(size-holdout)*32).reshape(-1,32)))
        for path in fixed:validation.append(torch.from_numpy(np.fromfile(path,dtype=np.uint8,count=holdout*32 if holdout else -1).reshape(-1,32)))
        if not validation or sum(len(rows) for rows in validation)==0:raise ValueError("Validation data is empty")
        self.names=[path.name for path in (self.paths if not fixed else map(pathlib.Path,fixed))]
        self.validation=torch.from_numpy(label(torch.cat(validation).numpy())).to(device)
        self.validation_sizes=[len(v) for v in validation]
        self.slots=min(capacity//self.CHUNK,max(1,sum(self.sizes())))
        self.pool=torch.empty((self.slots*self.CHUNK,self.validation.shape[1]),dtype=torch.uint8,device=device)
        self.loaded=0
        self.cursor=0
        self.pending=[]
        self.lock=threading.Lock()
        self.ready=threading.Semaphore(0)
        self.space=threading.Semaphore(8)
        threading.Thread(target=self.read,daemon=True).start()

    def sizes(self):
        return [max(1,(path.stat().st_size//32-self.holdout)//self.CHUNK) for path in self.paths]

    def read(self):
        order=[]
        while True:
            if not order:
                order=[(i,k) for i,n in enumerate(self.sizes()) for k in range(n)]
                self.random.shuffle(order)
            i,k=order.pop()
            raw=np.fromfile(self.paths[i],dtype=np.uint8,count=self.CHUNK*32,offset=int(k)*self.CHUNK*32).reshape(-1,32)
            if len(raw)<self.CHUNK:raw=raw[self.random.integers(0,len(raw),self.CHUNK)]
            raw=self.label(raw)
            self.space.acquire()
            with self.lock:self.pending.append(torch.from_numpy(raw))
            self.ready.release()

    def refresh(self,wait=False):
        if not self.ready.acquire(blocking=wait):return False
        with self.lock:raw=self.pending.pop(0)
        self.pool[self.cursor*self.CHUNK:(self.cursor+1)*self.CHUNK]=raw.to(self.device)
        self.space.release()
        self.cursor=(self.cursor+1)%self.slots
        self.loaded+=1
        return True

    def fill(self):
        while self.loaded<self.slots:self.refresh(True)

    def batch(self,size):
        return self.pool[torch.randint(len(self.pool),(size,),device=self.device)]

class Labels:
    def __init__(self,path,teacher):
        self.library=ctypes.CDLL(str(path))
        self.library.aegis_links.argtypes=[ctypes.c_void_p,ctypes.c_longlong,ctypes.c_void_p]
        self.library.aegis_links.restype=None
        if self.library.aegis_links_width()!=INPUTS-32:raise SystemExit("The link library does not match this trainer")
        self.workers=concurrent.futures.ThreadPoolExecutor(4)
        self.teacher=None
        if not teacher:
            return
        self.teacher=ctypes.CDLL(str(teacher))
        self.teacher.teach.argtypes=[ctypes.c_void_p,ctypes.c_longlong,ctypes.c_void_p]
        self.teacher.teach.restype=None
        if self.teacher.teach_width()!=HINTS:raise SystemExit("The teacher library does not match this trainer")
        self.teacher.teach(None,0,None)

    def __call__(self,rows):
        rows=np.ascontiguousarray(rows)
        output=np.empty((len(rows),WIDTH if self.teacher else INPUTS),dtype=np.uint8)
        def part(begin):
            piece=np.ascontiguousarray(rows[begin:begin+16384])
            batch = output[begin:begin+len(piece)]
            batch[:, :32] = piece
            links = np.empty((len(piece), INPUTS-32), dtype=np.uint8)
            self.library.aegis_links(piece.ctypes.data,len(piece),links.ctypes.data)
            batch[:, 32:INPUTS] = links
            if self.teacher:
                hints=np.empty((len(piece),HINTS),dtype=np.int16)
                self.teacher.teach(piece.ctypes.data,len(piece),hints.ctypes.data)
                batch[:, INPUTS:] = hints.view(np.uint8)
        list(self.workers.map(part,range(0,len(rows),16384)))
        return output

class Decoder:
    def __init__(self,device):
        self.bits=torch.arange(8,device=device,dtype=torch.uint8)
        self.buckets=torch.tensor(BUCKET_MAP,device=device)
        self.device=device
        self.places=torch.arange(32,device=device,dtype=torch.int32)
        self.links=torch.tensor(LINK_ROWS,device=device)
        self.worth=torch.tensor(MATERIAL,device=device)

    def __call__(self,rows):
        n=len(rows)
        mask=((rows[:,:8,None]>>self.bits)&1).reshape(n,64)
        count=mask.sum(1)
        row,square=mask.nonzero(as_tuple=True)
        offsets=count.cumsum(0)-count
        rank=torch.arange(len(row),device=self.device)-offsets[row]
        code=(rows[row,8+rank//2]>>((rank%2)*4).to(torch.uint8))&15
        code=code.long()
        kind,color=code&7,code>>3
        own=torch.zeros(n,dtype=torch.long,device=self.device)
        rival=torch.zeros(n,dtype=torch.long,device=self.device)
        king=kind==5
        a=king&(color==0)
        b=king&(color==1)
        own[row[a]]=square[a]
        rival[row[b]]=square[b]^56
        flip_own=torch.where((own&7)>=4,7,0)[row]
        flip_rival=torch.where((rival&7)>=4,7,0)[row]
        first=self.buckets[own][row]*PLANES+(kind+color*6)*64+(square^flip_own)
        second=self.buckets[rival][row]*PLANES+(kind+(1-color)*6)*64+(square^56^flip_rival)
        packed=rows[:,32:INPUTS].reshape(-1,4).contiguous().view(torch.int32).reshape(n,32)
        where,slot,target=((packed[:,:,None]>>self.places)&1).nonzero(as_tuple=True)
        start=offsets[where]
        attacker,victim=start+slot,start+target
        mutual=kind[attacker]==kind[victim]
        both=torch.cat([row,where])
        order=torch.sort(both.to(torch.int16),stable=True).indices
        views=[]
        for plain,oriented,piece in ((first,square^flip_own,kind+color*5),(second,square^56^flip_rival,kind+(1-color)*5)):
            swap=mutual&(oriented[attacker]>oriented[victim])
            a,v=torch.where(swap,victim,attacker),torch.where(swap,attacker,victim)
            views.append(torch.cat([plain,KING_BUCKETS*PLANES+self.links[piece[a],oriented[a],piece[v],oriented[v]]])[order])
        first,second=views
        total=count+torch.bincount(where,minlength=n)
        offsets=total.cumsum(0)-total
        values=rows[:,24].to(torch.int32)|(rows[:,25].to(torch.int8).to(torch.int32)<<8)
        self.material=torch.zeros(n,device=self.device).index_add_(0,row,self.worth[kind])
        if rows.shape[1] > INPUTS:
            self.hint=rows[:,INPUTS:].contiguous().view(torch.int16).reshape(n,OUTPUTS,L2+1).float()
        return first,second,offsets,((count-1)//4).clamp(0,OUTPUTS-1).long(),values.float(),rows[:,26].float()/2,rows[:,27],rows[:,28]

class SparseSum(torch.autograd.Function):
    @staticmethod
    def forward(context,weight,index,offsets):
        ends=torch.cat([offsets,offsets.new_tensor([len(index)])])
        context.save_for_backward(index,ends)
        context.features=len(weight)
        matrix=torch.sparse_csr_tensor(ends,index,torch.ones(len(index),device=weight.device,dtype=weight.dtype),(len(offsets),len(weight)),check_invariants=False)
        return matrix@weight

    @staticmethod
    def backward(context,gradient):
        index,ends=context.saved_tensors
        order=torch.argsort(index,stable=True)
        row=torch.repeat_interleave(torch.arange(len(gradient),device=index.device),ends[1:]-ends[:-1],output_size=len(index))[order]
        starts=torch.cat([index.new_zeros(1),torch.bincount(index,minlength=context.features).cumsum(0)])
        matrix=torch.sparse_csr_tensor(starts,row,torch.ones(len(index),device=index.device,dtype=gradient.dtype),(context.features,len(gradient)),check_invariants=False)
        return matrix@gradient,None,None

def rounded(value, scale, low=None, high=None):
    quantized = (value.detach() * scale).round()
    if low is not None:
        quantized.clamp_(low, high)
    return value + (quantized / scale - value).detach()


class PairedViews(torch.autograd.Function):
    @staticmethod
    def forward(context,weight,bias,index,ends,quantized):
        hidden=weight.shape[1]-OUTPUTS
        half=hidden//2
        ones=torch.ones(len(index),device=weight.device,dtype=weight.dtype)
        x=torch.sparse_csr_tensor(ends,index,ones,(len(ends)-1,len(weight)),check_invariants=False)@weight
        square=x[:,hidden:].clone()
        x=(x[:,:hidden]+bias).clamp_(0,1)
        if quantized:
            x = (x * QA).round()
            product = torch.floor(x[:, :half] * x[:, half:] / 512) * (512 / (QA * QA))
            x = (x / QA).half()
        else:
            x = x.half()
            product = x[:, :half] * x[:, half:]
        context.save_for_backward(x,index,ends)
        context.features=len(weight)
        return product,square

    @staticmethod
    def backward(context,gradient,other):
        x,index,ends=context.saved_tensors
        half,rows=x.shape[1]//2,len(x)
        full=torch.cat([x[:,half:]*gradient,x[:,:half]*gradient],1).mul_((x>0)&(x<1)).float()
        order=torch.sort(index,stable=True).indices
        row=torch.repeat_interleave(torch.arange(rows,device=index.device,dtype=torch.int32),ends[1:]-ends[:-1],output_size=len(index))[order]
        starts=torch.cat([ends.new_zeros(1),torch.bincount(index,minlength=context.features).cumsum(0).to(ends.dtype)])
        matrix=torch.sparse_csr_tensor(starts,row,torch.ones(len(index),device=index.device),(context.features,rows),check_invariants=False)
        return matrix@torch.cat([full,other],1),full.sum(0),None,None,None

class Evaluator(nn.Module):
    def __init__(self,hidden=HIDDEN):
        super().__init__()
        self.hidden=hidden
        self.feature=nn.Parameter(torch.zeros(KING_BUCKETS,PLANES,hidden))
        self.links=nn.Parameter(torch.zeros(LINKS,hidden))
        self.common=nn.Parameter(torch.zeros(10*64*10,hidden))
        piece,_,victim,target=np.nonzero(LINK_ROWS>=0)
        group=np.empty(LINKS,dtype=np.int64)
        group[LINK_ROWS[LINK_ROWS>=0]]=(piece*64+target)*10+victim
        self.register_buffer("group",torch.from_numpy(group),persistent=False)
        self.shared=nn.Parameter(torch.empty(PLANES,hidden).uniform_(-0.05,0.05))
        self.bias=nn.Parameter(torch.full((hidden,),0.05))
        self.l1=nn.Parameter(torch.empty(OUTPUTS,hidden,L2).uniform_(-1,1)*math.sqrt(6/(hidden+L2)))
        self.b1=nn.Parameter(torch.zeros(OUTPUTS,L2))
        self.l2=nn.Parameter(torch.empty(OUTPUTS,2*L2,L3).uniform_(-1,1)*math.sqrt(6/(2*L2+L3)))
        self.b2=nn.Parameter(torch.zeros(OUTPUTS,L3))
        self.l3=nn.Parameter(torch.empty(OUTPUTS,L3).uniform_(-1,1)*math.sqrt(6/(L3+1)))
        self.b3=nn.Parameter(torch.zeros(OUTPUTS))
        self.l3b=nn.Parameter(torch.zeros(OUTPUTS,L3))
        self.l4=nn.Parameter(torch.zeros(OUTPUTS,2*L2))
        self.l5=nn.Parameter(torch.zeros(OUTPUTS,L2))
        self.pfeature=nn.Parameter(torch.zeros(KING_BUCKETS,PLANES,OUTPUTS))
        self.plinks=nn.Parameter(torch.zeros(LINKS,OUTPUTS))
        self.pcommon=nn.Parameter(torch.zeros(10*64*10,OUTPUTS))
        worth=torch.tensor(PIECE+tuple(-x for x in PIECE))/TEACHER_SCALE/PSQT_UNIT
        self.pshared=nn.Parameter(worth.repeat_interleave(64)[:,None].repeat(1,OUTPUTS))
        self.frozen_rows = None
        self.quantized = False

    @torch.no_grad()
    def freeze_inputs(self):
        self.requires_grad_(False)
        for layer in (self.b1, self.l2, self.b2, self.l3, self.l3b, self.l4, self.l5, self.b3):
            layer.requires_grad_(True)
        rows = (self.rows() * QA).round().clamp_(-500, 500)
        rows[KING_BUCKETS * PLANES:].clamp_(-127, 127)
        square = (self.square_rows() * (PSQT_UNIT * SQUARE_SCALE)).round()
        self.frozen_rows = torch.cat([rows, square], 1)
        self.frozen_bias = (self.bias * QA).round().clamp_(-8000, 8000)
        self.frozen_l1 = (self.l1 * QB).round().clamp_(-127, 127) * (512 / (QB * QA * QA))

    def head(self,x,bucket):
        row=torch.arange(len(x),device=x.device)
        first = self.l1
        second = self.l2
        if self.frozen_rows is not None:
            first = self.frozen_l1
        elif self.quantized:
            first = rounded(first, QB, -127, 127)
        if self.quantized or self.frozen_rows is not None:
            second = rounded(second, MIXED_UNIT, -32767, 32767)
        self.hidden_values=(x@first.transpose(0,1).reshape(self.hidden,-1).to(x.dtype)).reshape(-1,OUTPUTS,L2).float()+self.b1
        raw=self.hidden_values[row,bucket]
        y=torch.cat([(raw*raw).clamp(max=1),raw.clamp(0,1)],1)
        mixed = y
        if self.quantized or self.frozen_rows is not None:
            mixed = rounded(y, MIXED_SCALE)
        z=(mixed@second.transpose(0,1).reshape(2*L2,-1)).reshape(-1,OUTPUTS,L3)[row,bucket]+self.b2[bucket]
        return (z.clamp(0,1)*self.l3[bucket]).sum(1)+((z*z).clamp(max=1)*self.l3b[bucket]).sum(1)+(y*self.l4[bucket]).sum(1)+(raw*self.l5[bucket]).sum(1)+self.b3[bucket]

    def forward(self,first,second,offsets,bucket,material):
        index=torch.cat([first,second]).to(torch.int32)
        ends=torch.cat([offsets,offsets+len(first),offsets.new_tensor([len(index)])]).to(torch.int32)
        if self.frozen_rows is not None:
            sums = SparseSum.apply(self.frozen_rows, index, ends[:-1])
            values = (sums[:, :self.hidden] + self.frozen_bias).clamp_(0, QA)
            left, right = values.chunk(2, dim=1)
            views = torch.floor(left * right / 512)
            square = sums[:, self.hidden:] / (PSQT_UNIT * SQUARE_SCALE)
        else:
            rows = self.rows()
            bias = self.bias
            if self.quantized:
                pieces, links = rows.split([KING_BUCKETS * PLANES, LINKS])
                rows = torch.cat([rounded(pieces, QA, -500, 500), rounded(links, QA, -127, 127)])
                bias = rounded(bias, QA, -8000, 8000)
            weight=torch.cat([rows,self.square_rows()],1)
            views,square=PairedViews.apply(weight,bias,index,ends,self.quantized)
        views=torch.cat(views.chunk(2),1)
        self.activity=views.mean(dtype=torch.float32)
        if self.frozen_rows is not None:
            self.activity *= 512 / (QA * QA)
        positional=self.head(views,bucket)
        own,rival=square.chunk(2)
        self.square_values=(own-rival)*(PSQT_UNIT/2)
        self.square_value=self.square_values[torch.arange(len(own),device=own.device),bucket]
        value=self.square_value+positional
        value=value-value*(self.square_value-positional).abs().clamp(max=30)*(TEACHER_SCALE/18236)
        return value*(1+material/91000)

    def square_rows(self):
        return torch.cat([(self.pfeature+self.pshared).reshape(-1,OUTPUTS),self.plinks+self.pcommon[self.group]])

    def hint_loss(self,hint,bucket,spread):
        goal=hint[:,:,:L2]/4096
        y=self.hidden_values
        error=y-goal
        bounded=torch.where(goal>=1,(1-y).clamp(min=0),torch.where(goal<=-1,(y+1).clamp(min=0),error))
        error=torch.cat([bounded[:,:,:L2-2],error[:,:,L2-2:]],2).abs()
        square=(self.square_values-hint[:,:,L2]/TEACHER_SCALE).abs()
        own=torch.arange(len(y),device=y.device)
        self.hint_error=(error.detach()[own,bucket].clamp(max=2)**2).mean()
        loss=(error*error/(1+error)).mean(2)+square*square/(1+square)
        return loss[own,bucket].mean()+spread*loss.mean()

    def rows(self):
        return torch.cat([(self.feature+self.shared).reshape(-1,self.hidden),self.links+self.common[self.group]])

    def exact_views(self,weight,index,ends):
        x=(SparseSum.apply(weight,index.long(),ends[:-1].long())+self.bias).clamp(0,1)
        return x[:,:self.hidden//2]*x[:,self.hidden//2:]

    @torch.no_grad()
    def constrain(self):
        limit=127/QB
        self.l1.clamp_(-limit,limit)
        self.feature.clamp_(-1.4,1.4)
        self.shared.clamp_(-0.55,0.55)
        self.links.clamp_(-0.25,0.25)
        self.common.clamp_(-0.248,0.248)

@torch.no_grad()
def quantize(model):
    feature=torch.round(model.rows()*QA).clamp(-500,500).to(torch.int16).cpu().numpy()
    feature[KING_BUCKETS * PLANES:].clip(-127, 127, out=feature[KING_BUCKETS * PLANES:])
    bias=torch.round(model.bias*QA).clamp(-8000,8000).to(torch.int16).cpu().numpy()
    l1=torch.round(model.l1*QB).clamp(-127,127).to(torch.int8).cpu().numpy()
    b1=torch.round(model.b1*QB*QA*QA/512).to(torch.int32).cpu().numpy()
    l2=torch.round(model.l2*MIXED_UNIT).clamp(-32767,32767).to(torch.int16).cpu().numpy()
    square=torch.round(model.square_rows()*PSQT_UNIT*SQUARE_SCALE).to(torch.int32).cpu().numpy()
    b2,l3,l3b,l4,l5,b3=[p.float().cpu().numpy().astype("<f4") for p in (model.b2,model.l3,model.l3b,model.l4,model.l5,model.b3)]
    return feature,square,bias,l1,b1,l2,b2,l3,l3b,l4,l5,b3

@torch.no_grad()
def regroup(active,order):
    """groups active neurons to reduce how many groups the evaluator reads"""
    order=order.clone()
    x=active[:,order]
    slots=torch.arange(len(order),device=x.device)
    def others(ids):
        members=x.reshape(len(x),-1,4)[:,ids//4]
        members[:,torch.arange(len(ids),device=x.device),ids%4]=0
        return members.amax(2)
    def costs(ids):
        rest=others(ids)
        return rest.sum(0)[:,None]+x.sum(0)[None]-rest.T@x
    cost=costs(slots)
    while True:
        current=cost.diag()
        gain=current[:,None]+current[None]-cost-cost.T
        gain[slots[:,None]//4==slots[None]//4]=0
        a,b=divmod(int(gain.argmax()),len(slots))
        if gain[a,b]<=0.5:
            return order
        x[:,[a,b]]=x[:,[b,a]]
        order[[a,b]]=order[[b,a]]
        cost[:,[a,b]]=cost[:,[b,a]]
        changed=torch.cat([slots[a//4*4:a//4*4+4],slots[b//4*4:b//4*4+4]])
        cost[changed]=costs(changed)

@torch.no_grad()
def arrange(model,rows,decoder):
    first,second,offsets,_,*_=decoder(rows)
    weight=model.rows()
    half=model.hidden//2
    active=[]
    for index in (first,second):
        x=torch.floor((SparseSum.apply(weight,index,offsets)+model.bias).clamp(0,1)*QA)
        active.append(x[:,:half]*x[:,half:]>=512)
    active=torch.cat(active).float()
    remaining=active.mean(0).sort(descending=True).indices.tolist()
    together=(active.T@active).cpu()
    frequency=together.diag().clone()
    order=[]
    while remaining:
        group=[remaining.pop(0)]
        while len(group)<4:
            pool=torch.tensor(remaining)
            score=together[group][:,pool].amax(0)-0.5*(frequency[pool]-frequency[group[0]]).abs()
            group.append(remaining.pop(int(score.argmax())))
        order+=group
    order=regroup(active,torch.tensor(order,device=rows.device))
    both=torch.cat([order,order+half])
    model.feature.copy_(model.feature[:,:,both])
    model.shared.copy_(model.shared[:,both])
    model.links.copy_(model.links[:,both])
    model.common.copy_(model.common[:,both])
    model.bias.copy_(model.bias[both])
    model.l1.copy_(model.l1[:,both])
    grouped=active[:,order].reshape(len(active),-1,4).amax(2).mean().item()
    return active.mean().item(),grouped

def export(model,path):
    feature,square,bias,l1,b1,l2,b2,l3,l3b,l4,l5,b3=quantize(model)
    grouped=l1.reshape(OUTPUTS,model.hidden//4,4,L2).transpose(0,1,3,2)
    paired=l2.reshape(OUTPUTS,L2,2,L3).transpose(0,1,3,2)
    plain,links=np.split(feature,[KING_BUCKETS*PLANES])
    first,second=np.split(square,[KING_BUCKETS*PLANES])
    rows=lambda values,extra:np.concatenate([np.ascontiguousarray(values).view(np.uint8).reshape(len(values),-1),extra.view(np.uint8).reshape(len(extra),-1)],1)
    payload=b""
    for x in (rows(plain,first),rows(links.astype(np.int8),second),bias,grouped,b1,paired,b2,l3,l3b,l4,l5,b3):
        payload+=np.ascontiguousarray(x).tobytes()
        payload+=b"\0"*(-len(payload)%64)
    payload+=b"\0"*(-len(payload)%64)
    header=struct.pack("<8s8IQ",MAGIC,KING_BUCKETS*PLANES,model.hidden,L2,L3,OUTPUTS,QA,QB,SCALE,fnv(payload))
    header+=struct.pack("<I",LINKS)
    header+=b"\0"*(64-len(header))
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(".tmp")
    temporary.write_bytes(header+payload)
    temporary.replace(path)

def load_exported_network(model,path):
    raw=pathlib.Path(path).read_bytes()
    if len(raw)<64 or raw[:8]!=MAGIC:
        raise ValueError("Incompatible starting network")
    shape=struct.unpack_from("<8I",raw,8)
    links=struct.unpack_from("<I",raw,48)[0]
    if shape!=(KING_BUCKETS*PLANES,HIDDEN,L2,L3,OUTPUTS,QA,QB,SCALE) or links!=LINKS:
        raise ValueError("Incompatible starting network architecture")
    payload=raw[64:]
    if fnv(payload)!=struct.unpack_from("<Q",raw,40)[0]:
        raise ValueError("Invalid starting network checksum")
    offset=0
    def take(dtype,shape):
        nonlocal offset
        count=int(np.prod(shape))
        values=np.frombuffer(payload,dtype=dtype,count=count,offset=offset).copy().reshape(shape)
        offset=(offset+values.nbytes+63)&~63
        return values
    plain=take(np.uint8,(KING_BUCKETS*PLANES,HIDDEN*2+OUTPUTS*4))
    link=take(np.uint8,(LINKS,HIDDEN+OUTPUTS*4))
    bias=take("<i2",(HIDDEN,))
    grouped=take("i1",(OUTPUTS,HIDDEN//4,L2,4))
    b1=take("<i4",(OUTPUTS,L2))
    paired=take("<i2",(OUTPUTS,L2,L3,2))
    b2=take("<f4",(OUTPUTS,L3))
    l3=take("<f4",(OUTPUTS,L3))
    l3b=take("<f4",(OUTPUTS,L3))
    l4=take("<f4",(OUTPUTS,2*L2))
    l5=take("<f4",(OUTPUTS,L2))
    b3=take("<f4",(OUTPUTS,))
    feature=plain[:,:HIDDEN*2].view("<i2").reshape(KING_BUCKETS,PLANES,HIDDEN).astype(np.float32)/QA
    square=plain[:,HIDDEN*2:].view("<i4").reshape(KING_BUCKETS,PLANES,OUTPUTS).astype(np.float32)/(PSQT_UNIT*SQUARE_SCALE)
    link_values=link[:,:HIDDEN].view(np.int8).reshape(LINKS,HIDDEN).astype(np.float32)/QA
    link_square=link[:,HIDDEN:].view("<i4").reshape(LINKS,OUTPUTS).astype(np.float32)/(PSQT_UNIT*SQUARE_SCALE)
    first=grouped.transpose(0,1,3,2).reshape(OUTPUTS,HIDDEN,L2).astype(np.float32)/QB
    second=paired.transpose(0,1,3,2).reshape(OUTPUTS,2*L2,L3).astype(np.float32)/MIXED_UNIT
    with torch.no_grad():
        model.feature.copy_(torch.from_numpy(feature))
        model.shared.zero_()
        model.links.copy_(torch.from_numpy(link_values))
        model.common.zero_()
        model.bias.copy_(torch.from_numpy(bias.astype(np.float32)/QA))
        model.l1.copy_(torch.from_numpy(first))
        model.b1.copy_(torch.from_numpy(b1.astype(np.float32)/(QB*QA*QA/512)))
        model.l2.copy_(torch.from_numpy(second))
        for parameter,values in ((model.b2,b2),(model.l3,l3),(model.l3b,l3b),(model.l4,l4),(model.l5,l5),(model.b3,b3)):
            parameter.copy_(torch.from_numpy(values.copy()))
        model.pfeature.copy_(torch.from_numpy(square))
        model.pshared.zero_()
        model.plinks.copy_(torch.from_numpy(link_square))
        model.pcommon.zero_()
    if offset!=len(payload):raise ValueError("Invalid starting network payload size")

def reference(model,rows):
    feature,square,bias,l1,b1,l2,b2,l3,l3b,l4,l5,b3=quantize(model)
    decoder=Decoder(torch.device("cpu"))
    rows=rows.cpu()
    first,second,offsets,bucket,*_=decoder(rows)
    offsets=offsets.tolist()+[len(first)]
    result=[]
    for i in range(len(rows)):
        views=[]
        for index in (first,second):
            value=np.clip(feature[index[offsets[i]:offsets[i+1]].numpy()].sum(0,dtype=np.int32)+bias,0,QA)
            half=len(value)//2
            views.append((value[:half]*value[half:])>>9)
        b=int(bucket[i])
        y=(np.concatenate(views)@l1[b].astype(np.int32)+b1[b]).astype(np.float32)*np.float32(1/(QB*QA*QA/512))
        raw=y
        y=np.concatenate([np.minimum(raw*raw,1),np.clip(raw,0,1)])
        mixed = np.rint(y * MIXED_SCALE) / MIXED_SCALE
        z=mixed@(l2[b].astype(np.float32)/MIXED_UNIT)+b2[b]
        positional=np.clip(z,0,1)@l3[b]+np.minimum(z*z,1)@l3b[b]+y@l4[b]+raw@l5[b]+b3[b]
        own,rival=[int(square[index[offsets[i]:offsets[i+1]].numpy(),b].sum(dtype=np.int64)) for index in (first,second)]
        value=(own-rival)*0.5/SQUARE_SCALE
        value,gap=value+positional,abs(value-positional)
        value-=value*min(gap,30)*TEACHER_SCALE/18236
        result.append(float(value*(1+float(decoder.material[i])/91000)*SCALE))
    return result

def fen_of(row):
    record=np.frombuffer(bytes(row[:32].cpu().numpy()),dtype=RECORD)[0]
    board=[None]*64
    index=0
    for s in range(64):
        if int(record["occupancy"])>>s&1:
            code=int(record["pieces"][index//2])>>(index%2*4)&15
            board[s]="PNBRQK"[code&7] if code<8 else "pnbrqk"[code&7]
            index+=1
    ranks=[]
    for r in range(7,-1,-1):
        text,empty="",0
        for f in range(8):
            piece=board[r*8+f]
            if piece is None:empty+=1
            else:
                text+=(str(empty) if empty else "")+piece
                empty=0
        ranks.append(text+(str(empty) if empty else ""))
    return "/".join(ranks)+" w - - 0 1"

def write_vectors(model,rows,path):
    sample=rows[torch.linspace(0,len(rows)-1,256).long()]
    pathlib.Path(path).write_text(json.dumps([{"fen":fen_of(row),"expected":value} for row,value in zip(sample,reference(model,sample))]),encoding="utf-8")

def targets(values,result,kind,weight):
    p=torch.sigmoid(values/TEACHER_SCALE)
    share=torch.where(kind==1,0.0,weight)
    return p*(1-share)+result.clamp(max=1)*share

@torch.no_grad()
def validate(model,data,decoder,batch):
    model.eval()
    output,start={},0
    for name,size in zip(data.names,data.validation_sizes):
        loss=mae=total=0.0
        for rows in data.validation[start:start+size].split(batch):
            first,second,offsets,bucket,values,result,kind,_=decoder(rows)
            prediction=model(first,second,offsets,bucket,decoder.material)
            loss+=(torch.sigmoid(prediction)-torch.sigmoid(values/TEACHER_SCALE)).square().sum().item()
            near=values.abs()<800
            mae+=(prediction*TEACHER_SCALE-values)[near].abs().sum().item()
            total+=near.sum().item()
        output[name]={"wdl_rmse":math.sqrt(loss/size),"mae_internal":mae/max(1,total)}
        start+=size
    model.train()
    return output

def train(args):
    begin=time.perf_counter()
    torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32=not (args.refine_head or args.quantized)
    data=Corpus(args.data,device,args.capacity,args.holdout,args.validation,args.seed,Labels(args.links,args.teacher if args.hint else None))
    data.fill()
    decoder=Decoder(device)
    model=Evaluator(args.hidden)
    if args.resume:model.load_state_dict(torch.load(args.resume,map_location="cpu"))
    elif args.init_network:load_exported_network(model,args.init_network)
    model.to(device)
    model.quantized = args.quantized
    if args.refine_head:
        model.freeze_inputs()
    decay=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(decay,lr=args.lr,betas=(0.9,0.999),weight_decay=args.weight_decay,fused=device.type=="cuda")
    print(f"{len(data.pool):,} pooled of {sum(data.sizes())*data.CHUNK:,} training and {len(data.validation):,} validation positions, loaded in {time.perf_counter()-begin:.1f}s",flush=True)
    history=[]
    running=torch.zeros((),device=device)
    hinted=torch.zeros((),device=device)
    activity=torch.zeros((),device=device)
    tick=time.perf_counter()
    warm=max(1,min(1000,args.steps//20))
    if args.resume or args.init_network:
        history.append({"step": 0, "validation": validate(model, data, decoder, args.batch)})
        print("Initial validation", history[-1]["validation"], flush=True)
    for step in range(args.begin+1,args.steps+1):
        progress=max(0,step-warm)/max(1,args.steps-warm)
        rate=args.lr*min(1,(step-args.begin)/warm)*(args.final+(1-args.final)*0.5*(1+math.cos(math.pi*progress)))
        for group in optimizer.param_groups:group["lr"]=rate
        if step%args.refresh==0:data.refresh()
        rows=data.batch(args.batch)
        first,second,offsets,bucket,values,result,kind,_=decoder(rows)
        prediction=torch.sigmoid(model(first,second,offsets,bucket,decoder.material))
        loss=(prediction-targets(values,result,kind,args.outcome_weight)).abs().pow(2.5).mean()+args.sparsity*model.activity
        if args.hint:
            loss=loss+args.hint*(1-0.97*step/args.steps)*model.hint_loss(decoder.hint,bucket,args.spread)
            hinted+=model.hint_error
        optimizer.zero_grad(set_to_none=True)
        (loss*LOSS_SCALE).backward()
        optimizer.step()
        if not args.refine_head and (step%4==0 or step==args.steps):model.constrain()
        running+=loss.detach()
        activity+=model.activity.detach()
        if step%args.report==0 or step==args.steps:
            steps = step - max(args.begin, (step - 1) // args.report * args.report)
            average,active=running.item()/steps,activity.item()/steps
            running.zero_()
            activity.zero_()
            seconds=time.perf_counter()-tick
            scores=validate(model,data,decoder,args.batch)
            history.append({"step":step,"loss":average,"learning_rate":rate,"validation":scores})
            text="  ".join(f"{name} rmse {s['wdl_rmse']:.5f} mae {s['mae_internal']:.1f}" for name,s in scores.items())
            print(f"step {step}/{args.steps} loss {average:.6f} act {active:.4f} hint {(hinted.item()/steps)**0.5:.4f} loaded {data.loaded} {steps*args.batch/seconds/1000:.0f}k pos/s  {text}",flush=True)
            if not math.isfinite(average):raise SystemExit("Training diverged")
            if args.checkpoint:
                checkpoint=pathlib.Path(args.checkpoint)
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                temporary=checkpoint.with_suffix(checkpoint.suffix+".new")
                torch.save(model.state_dict(),temporary)
                temporary.replace(checkpoint)
            hinted.zero_()
            tick=time.perf_counter()
    if args.refine_head:
        neurons, groups = None, None
    else:
        neurons,groups=arrange(model,data.validation[-60000:],decoder)
        print(f"active neurons {neurons:.3f}, active groups {groups:.3f}",flush=True)
    if args.checkpoint:
        checkpoint=pathlib.Path(args.checkpoint)
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save(model.state_dict(),checkpoint)
    export(model,args.output)
    write_vectors(model,data.validation,args.vectors)
    pathlib.Path(args.metrics).write_text(json.dumps({"quantized":args.quantized,"refine_head":args.refine_head,"training_positions":sum(data.sizes())*data.CHUNK,"chunks_loaded":data.loaded,"validation_positions":len(data.validation),"files":[pathlib.Path(p).name for p in args.data],
        "samples_seen":args.steps*args.batch,"teacher":"Stockfish 19","architecture":{"king_buckets":KING_BUCKETS,"hidden":args.hidden,"l2":L2,"l3":L3,"output_buckets":OUTPUTS,"attack_links":LINKS},"intermediate_targets":{"weight":args.hint,"spread":args.spread},
        "outcome_weight":args.outcome_weight,"sparsity":args.sparsity,"learning_rate":args.lr,"seed":args.seed,"active_neurons":neurons,"active_groups":groups,"history":history,"seconds":round(time.perf_counter()-begin,1)},indent=2),encoding="utf-8")
    print(f"Exported {args.output} after {time.perf_counter()-begin:.0f}s",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",nargs="+",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--metrics",required=True)
    p.add_argument("--vectors",required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--resume",help="checkpoint to start from")
    p.add_argument("--init-network",help="starting AEGISN13 network")
    p.add_argument("--begin",type=int,default=0,help="steps already done when continuing an interrupted run")
    p.add_argument("--links",required=True)
    p.add_argument("--teacher")
    p.add_argument("--refine-head", action="store_true", help="fit the output layers using the quantized inputs from a checkpoint")
    p.add_argument("--quantized", action="store_true", help="train all layers with the engine's integer rounding")
    p.add_argument("--hidden",type=int,default=HIDDEN)
    p.add_argument("--steps",type=int,default=40000)
    p.add_argument("--batch",type=int,default=16384)
    p.add_argument("--lr",type=float,default=1e-3)
    p.add_argument("--final",type=float,default=0.005)
    p.add_argument("--weight-decay",type=float,default=0.0)
    p.add_argument("--sparsity",type=float,default=0.0)
    p.add_argument("--validation",nargs="*",default=[])
    p.add_argument("--outcome-weight",type=float,default=0.25)
    p.add_argument("--report",type=int,default=2000)
    p.add_argument("--holdout",type=int,default=400000)
    p.add_argument("--capacity",type=int,default=200_000_000)
    p.add_argument("--refresh",type=int,default=12)
    p.add_argument("--spread",type=float,default=8.0)
    p.add_argument("--hint",type=float,default=0.4)
    p.add_argument("--seed",type=int,default=20261224)
    args = p.parse_args()
    if args.resume and args.init_network:
        p.error("choose one starting network")
    if args.refine_head and args.quantized:
        p.error("choose one training mode")
    if args.refine_head:
        if not args.resume:
            p.error("--refine-head requires --resume")
        args.hint = args.sparsity = 0.0
    elif args.hint and not args.teacher:
        p.error("intermediate targets require --teacher or --hint 0")
    train(args)

if __name__=="__main__":
    main()
