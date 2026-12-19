"""Make the distilled image encoder match each original LiteRT signature."""
from pathlib import Path
import numpy as np
from convert import Graph, B, T, t, build
from measure import FILES
import sys

def encoder(source,full,dest):
    m=Graph(source)
    seq=[]
    for op in m.ops:
        if m.opcode(op) in (B.CONV_2D,B.DEPTHWISE_CONV_2D,B.TRANSPOSE_CONV):
            i=op.inputs[1]
            a=m.ts[i]
            w=m.read(i)
            assert a.type==T.FLOAT32 and np.isfinite(w).all()
            m.put(i,w.astype('<f2'))
            a.type=T.FLOAT16
            wid=m.tensor(a.shape)
            seq.append(m.op('DEQUANTIZE',[i],wid,t.DequantizeOptionsT(),3))
            op.inputs=op.inputs.copy()
            op.inputs[1]=wid
        seq.append(op)
    m.ops[:]=seq
    sig,=m.m.signatureDefs
    sig.inputs[0].name=b'args_0' if full else b'pixel_values'
    m.ts[m.g.inputs[0]].name=b'serving_default_'+sig.inputs[0].name
    perm=m.tensor([4],T.INT32,[0,3,1,2])
    outputs=[]
    for j,i in enumerate(m.g.outputs):
        n=288>>j
        assert list(m.ts[i].shape)==[1,n,n,256]
        out=m.tensor([1,256,n,n])
        m.ops.append(m.op('TRANSPOSE',[i,perm],out,t.TransposeOptionsT()))
        if full:
            size=[1,n*n*256]
            flat=m.tensor(size)
            m.ops.append(m.op('RESHAPE',[out,m.tensor([2],T.INT32,size)],flat))
            out=flat
        outputs.append(out)
    if full:
        opt=t.ConcatenationOptionsT()
        opt.axis=1
        packed=m.tensor([1,27869184])
        m.ops.append(m.op('CONCATENATION',outputs,packed,opt))
        outputs=[packed]
    m.g.outputs=np.array(outputs,'i4')
    sig.outputs=[]
    for j,i in enumerate(outputs):
        item=t.TensorMapT()
        item.name=f'output_{j}'.encode()
        item.tensorIndex=i
        m.ts[i].name=b'serving_default_'+item.name+b'_output'
        sig.outputs.append(item)
    m.save(dest)

if __name__=='__main__':
    kind=sys.argv[1]
    build(kind,'native' if kind=='compact' else 'balanced',Path('original'),Path('evm'))
    encoder(Path('student/student_float32.tflite'),kind=='full',Path('evm')/FILES[kind][0])
