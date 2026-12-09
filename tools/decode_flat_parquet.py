import struct, ctypes, numpy as np, pandas as pd
from thrift.transport.TTransport import TMemoryBuffer
from thrift.protocol.TCompactProtocol import TCompactProtocol
from thrift.Thrift import TType
from pathlib import Path
import argparse

# Narrow fallback for this supplied flat, nullable Snappy / Parquet v1 dataset.
# Normal reproduction should use pandas.read_parquet with pyarrow.

def read(p,t):
 if t==TType.STRUCT:
  r={};p.readStructBegin()
  while True:
   _,typ,i=p.readFieldBegin()
   if typ==0:break
   r[i]=read(p,typ);p.readFieldEnd()
  p.readStructEnd();return r
 if t in (TType.LIST,TType.SET):
  typ,n=p.readListBegin(); r=[read(p,typ) for _ in range(n)];p.readListEnd();return r
 if t==TType.MAP:
  k,v,n=p.readMapBegin();r={read(p,k):read(p,v) for _ in range(n)};p.readMapEnd();return r
 return {2:p.readBool,3:p.readByte,4:p.readDouble,6:p.readI16,8:p.readI32,10:p.readI64,11:p.readBinary}[t]()
def parse(b):
 tr=TMemoryBuffer(b); r=read(TCompactProtocol(tr),12);return r,tr.cstringio_buf.tell()
lib=ctypes.CDLL('libsnappy.so.1'); lib.snappy_uncompress.argtypes=[ctypes.c_char_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
def uncompress(b,n):
 out=ctypes.create_string_buffer(n); size=ctypes.c_size_t(n); assert lib.snappy_uncompress(b,len(b),out,ctypes.byref(size))==0 and size.value==n;return out.raw

def hybrid(b,w,n):
 out=np.empty(n,dtype=np.int32); i=j=0
 while j<n:
  h=0;s=0
  while True:
   x=b[i];i+=1;h|=(x&127)<<s;s+=7
   if x<128:break
  if h&1:
   groups=h>>1;count=groups*8;nb=groups*w;take=min(count,n-j)
   if w:
    bits=np.unpackbits(np.frombuffer(b[i:i+nb],dtype=np.uint8),bitorder='little').reshape(-1,w)
    out[j:j+take]=bits[:take]@ (1<<np.arange(w,dtype=np.int32))
   else:out[j:j+take]=0
   i+=nb
  else:
   count=h>>1;nb=(w+7)//8;take=min(count,n-j);out[j:j+take]=int.from_bytes(b[i:i+nb],'little');i+=nb
  j+=take
 assert j==n
 return out

def plain(b,typ,n):
 if typ==6:
  vals=[];i=0
  for _ in range(n):
   k=struct.unpack_from('<I',b,i)[0];i+=4;vals.append(b[i:i+k].decode());i+=k
  assert i==len(b);return np.array(vals,dtype=object)
 dt={1:'<i4',2:'<i8',4:'<f4',5:'<f8'}[typ];return np.frombuffer(b,dtype=dt,count=n)

def col(f,d):
 assert d[4]==1;typ=d[1];offset=d.get(11,d[9]);end=offset+d[7];vals=[];dictionary=None;total=0
 while total<d[5]:
  f.seek(offset);h,hs=parse(f.read(65536));f.seek(offset+hs);b=uncompress(f.read(h[3]),h[2]);offset+=hs+h[3]
  if h[1]==2: dictionary=plain(b,typ,h[7][1]);continue
  assert h[1]==0,h
  count,encoding=h[5][1],h[5][2];dl=struct.unpack_from('<I',b)[0];valid=hybrid(b[4:4+dl],1,count).astype(bool);v=b[4+dl:];nn=int(valid.sum());out=np.full(count,None if typ==6 else np.nan,dtype=object if typ==6 else np.float64)
  if nn:
   if encoding in (8,2): out[valid]=dictionary[hybrid(v[1:],v[0],nn)]
   elif encoding==0:out[valid]=plain(v,typ,nn)
   else:raise ValueError(encoding)
  vals.append(out);total+=count
 assert total==d[5] and offset==end,(total,offset,end)
 return np.concatenate(vals)

if __name__ == '__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);a=p.parse_args()
 from sys import path
 path.insert(0,str(Path(__file__).resolve().parents[1]))
 from train_core_model import CORE_20
 names=CORE_20+['FIRE_YEAR','size_class','STATE','NWCG_GENERAL_CAUSE','FIRE_SIZE','FOD_ID'];cols={}
 with a.data.open('rb') as f:
  assert f.read(4)==b'PAR1';f.seek(-8,2);n,magic=struct.unpack('<I4s',f.read(8));assert magic==b'PAR1';f.seek(-8-n,2);m,_=parse(f.read(n));assert len(m[4])==1
  for c in m[4][0][1]:
   d=c[3];name=d[3][0].decode()
   if name in names:cols[name]=col(f,d)
 df=pd.DataFrame(cols);assert set(names)==set(df) and len(df)==m[3];assert df.FOD_ID.is_unique
 assert (np.select([df.FIRE_SIZE<10,df.FIRE_SIZE<300],[0,1],default=2)==df.size_class).all()
 policy=pd.read_csv(a.policy).set_index('column');
 for name in names:
  assert abs(df[name].isna().mean()*100-policy.loc[name,'missing_pct'])<.011, name
  assert df[name].nunique()==policy.loc[name,'n_unique'],name
 df.to_pickle(a.output);print(pd.crosstab(df.FIRE_YEAR,df.size_class))
