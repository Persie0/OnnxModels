"""Transform only the pinned SAM 3 LiteRT exports. Preserve all public signatures."""
from pathlib import Path
import copy, mmap, sys
import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as t

B, T = t.BuiltinOperator, t.TensorType

class Graph:
    def __init__(self, path):
        with path.open('rb') as f:
            self.raw = mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        self.m = t.ModelT.InitFromObj(t.Model.GetRootAsModel(self.raw,0))
        self.g, = self.m.subgraphs
        self.ts = self.g.tensors
        self.blobs = {i:memoryview(self.raw)[b.offset:b.offset+b.size]
                      for i,b in enumerate(self.m.buffers) if b.size}
        self.ops = self.g.operators

    def opcode(self, op):
        return self.m.operatorCodes[op.opcodeIndex].builtinCode

    def read(self, i):
        a = self.ts[i]
        buf = self.blobs.get(a.buffer,self.m.buffers[a.buffer].data)
        dt = {T.INT32:'<i4',T.FLOAT32:'<f4',T.FLOAT16:'<f2',T.BOOL:'?'}[a.type]
        return np.frombuffer(buf,dtype=dt).reshape(a.shape)

    def put(self, i, data):
        data = np.ascontiguousarray(data)
        a = self.ts[i]
        if a.buffer in self.blobs:
            self.blobs[a.buffer] = memoryview(data).cast('B')
        else:
            assert a.buffer != 0
            self.m.buffers[a.buffer].data = data.view('u1').reshape(-1)
        if data.size!=1: a.shape=np.array(data.shape,np.int32)

    def tensor(self, shape, dtype=T.FLOAT32, data=None):
        a=t.TensorT()
        a.shape=np.array(shape,np.int32)
        a.type=dtype
        a.name=f'sam_fast_{len(self.ts)}'.encode()
        a.hasRank=True
        if data is not None:
            b=t.BufferT()
            b.data=np.array(data,np.int32).view('u1')
            a.buffer=len(self.m.buffers)
            self.m.buffers.append(b)
        self.ts.append(a)
        return len(self.ts)-1

    def op(self, name, inputs, out, options=None, version=1):
        code=t.OperatorCodeT()
        code.builtinCode=code.deprecatedBuiltinCode=getattr(B,name)
        code.version=version
        op=t.OperatorT()
        op.opcodeIndex=len(self.m.operatorCodes)
        self.m.operatorCodes.append(code)
        op.inputs=np.array(inputs,np.int32)
        op.outputs=np.array([out],np.int32)
        if options is not None:
            op.builtinOptions=options
            op.builtinOptionsType=getattr(t.BuiltinOptions,type(options).__name__[:-1])
        return op

    def resize(self, src, dest):
        opt=t.ResizeBilinearOptionsT()
        opt.halfPixelCenters=True
        size=self.tensor([2],T.INT32,self.ts[dest].shape[1:3])
        return self.op('RESIZE_BILINEAR',[src,size],dest,opt,3)

    def trim(self):
        live=set(self.g.outputs)
        keep=[]
        for op in reversed(self.ops):
            if live.intersection(op.outputs):
                keep.append(op)
                live.update(op.inputs)
        self.ops[:]=keep[::-1]

    def save(self, path):
        # Keep the original appended buffer format and 64-byte alignment.
        def pack():
            b=flatbuffers.Builder(1024*1024)
            b.Finish(self.m.Pack(b),file_identifier=b'TFL3')
            return b.Output()
        pos=len(pack())
        for i,v in self.blobs.items():
            b=self.m.buffers[i]
            b.offset=(pos+63)//64*64
            b.size=len(v)
            pos=b.offset+b.size
        header=pack()
        with path.open('wb') as f:
            f.write(header)
            for i,v in self.blobs.items():
                target=self.m.buffers[i].offset
                assert target>=f.tell()
                f.write(bytes(target-f.tell()))
                f.write(v)
        print(path,path.stat().st_size,flush=True)

    def w8(self):
        # Quantize only matrix weights. Leave normalization, attention,
        # embeddings, convolutions and the output head in their original precision.
        fc={o.inputs[1] for o in self.ops if self.opcode(o)==B.FULLY_CONNECTED}
        changed=0
        for o in self.ops:
            if self.opcode(o)!=B.DEQUANTIZE or o.outputs[0] not in fc: continue
            i=o.inputs[0]
            a=self.ts[i]
            if a.type!=T.FLOAT16: continue
            w=self.read(i).astype('f4')
            scales=np.maximum(np.abs(w).max(axis=1)/127,1e-12)
            q=t.QuantizationParametersT()
            q.scale=scales
            q.zeroPoint=np.zeros(len(scales),np.int64)
            q.quantizedDimension=0
            a.type=T.INT8
            a.quantization=q
            self.put(i,np.rint(w/scales[:,None]).clip(-127,127).astype('i1'))
            self.m.operatorCodes[o.opcodeIndex].version=5
            changed+=1
        assert changed>=90, changed

    def trunk(self, full):
        # 48x48 patches instead of 72x72. Keep 24x24 local attention windows.
        # The input and the original high-resolution feature pyramid stay intact.
        cutoff=3066 if full else 2995
        end=self.ops[cutoff-1].outputs[0]
        assert list(self.ts[end].shape)==[1,72,72,1024]
        if full:
            for o in self.ops:
                if self.opcode(o)==B.CONCATENATION and len(o.inputs)==9:
                    o.inputs=o.inputs[:4].copy()  # global attention in 576-query chunks
            self.trim()
        cut=next(j for j,o in enumerate(self.ops) if o.outputs[0]==end)+1
        before=self.ops[:cut]
        after=self.ops[cut:]
        def remap(shape):
            a=np.array(shape,np.int32)
            for old,new in ((5184,2304),(72,48),(9,4),(144,64)):
                a[a==old]=new
            if (a==24).any() and a.size>=4:
                a[a==3]=2
            return a
        for o in before:
            for i in o.outputs:
                a=self.ts[i]
                a.shape=remap(a.shape)
            if self.opcode(o)==B.RESHAPE and o.builtinOptions is not None:
                o.builtinOptions.newShape=remap(o.builtinOptions.newShape)
        # Permutations, slice starts and reduction axes are not shapes.
        shape_ids=set()
        for o in before:
            k=self.opcode(o)
            if k in (B.RESHAPE,B.BROADCAST_TO,B.SLICE):
                shape_ids.add(o.inputs[-1])
        for i in shape_ids:
            self.put(i,remap(self.read(i)))
        # Retile absolute embeddings; regenerate the global rotary grid at
        # normalized positions. The local rotary grid remains unchanged.
        if full:
            self.put(332,self.read(332)[:,:48,:48,:])
        axis=np.arange(48,dtype='f4')[:,None]*.5*10000**(-np.arange(16,dtype='f4')/16)
        phase=np.concatenate([np.tile(axis,(48,1)),axis.repeat(48,axis=0)],axis=1)
        for i,func in zip((328,329) if full else (535,536),(np.sin,np.cos)):
            shape=remap(self.ts[i].shape)
            self.put(i,func(phase).astype('f4').reshape(shape))
        # Resize in NHWC after the original transpose.
        src=before[0].outputs[0]
        small=self.tensor([1,672,672,3])
        for o in before[1:]:
            if src in o.inputs: o.inputs=np.where(o.inputs==src,small,o.inputs).astype('i4')
            for i in o.outputs:
                a=self.ts[i]
                a.shape[a.shape==1008]=672
        large=self.tensor([1,72,72,1024])
        for o in after:
            if end in o.inputs: o.inputs=np.where(o.inputs==end,large,o.inputs).astype('i4')
        self.ops[:]=before[:1]+[self.resize(src,small)]+before[1:]+[self.resize(end,large)]+after

    def factor_tables(self, full, vision):
        # Reconstruct repeated rows/columns exactly, without changing any coefficients.
        prefix=[]
        def constant(x):
            x=np.ascontiguousarray(x)
            idx=self.tensor(x.shape)
            b=t.BufferT()
            b.data=x.view('u1').reshape(-1)
            self.ts[idx].buffer=len(self.m.buffers)
            self.m.buffers.append(b)
            return idx
        def tile(src, mult, dest):
            dims=self.tensor([len(mult)],T.INT32,mult)
            prefix.append(self.op('TILE',[src,dims],dest,t.TileOptionsT()))
        def free(i):
            b=self.ts[i].buffer
            del self.blobs[b]
            self.m.buffers[b]=t.BufferT()
            self.ts[i].buffer=0
        if vision:
            if not full: return
            x=self.read(332)
            base=x[:,:24,:24,:]
            assert np.array_equal(x,np.tile(base,(1,3,3,1)))
            free(332)
            tile(constant(base),[1,3,3,1],332)
        else:
            for i in ([469] if full else [219,228,237,246,255,264,417]):
                grid=self.read(i).reshape(72,72,256)
                y,x=grid[:,:1,:128],grid[:1,:,128:]
                assert np.array_equal(grid[:,:,:128],np.broadcast_to(y,(72,72,128)))
                assert np.array_equal(grid[:,:,128:],np.broadcast_to(x,(72,72,128)))
                free(i)
                left=self.tensor([72,72,128])
                right=self.tensor([72,72,128])
                tile(constant(y),[1,72,1],left)
                tile(constant(x),[72,1,1],right)
                opt=t.ConcatenationOptionsT()
                opt.axis=2
                joined=self.tensor([72,72,256])
                prefix.append(self.op('CONCATENATION',[left,right],joined,opt))
                prefix.append(self.op('RESHAPE',[joined,self.tensor([3],T.INT32,[1,5184,256])],i))
            if full:
                assert np.array_equal(self.read(90),grid.reshape(1,5184,256).transpose(0,2,1))
                free(90)
                prefix.append(self.op('TRANSPOSE',[469,self.tensor([3],T.INT32,[0,2,1])],90))
        self.ops[:0]=prefix

    def fold_transposes(self):
        # A @ transpose(K) as BatchMatMul(adj_y=True), through a batch reshape.
        producer={i:o for o in self.ops for i in o.outputs}
        for o in self.ops:
            if self.opcode(o)!=B.BATCH_MATMUL or o.builtinOptions.adjY: continue
            b=producer.get(o.inputs[1])
            if not b or self.opcode(b)!=B.RESHAPE: continue
            perm=producer.get(b.inputs[0])
            if not perm or self.opcode(perm)!=B.TRANSPOSE: continue
            if list(self.read(perm.inputs[1]))!=[0,1,3,2]: continue
            if list(self.ts[perm.outputs[0]].shape[-2:])!=list(self.ts[b.outputs[0]].shape[-2:]): continue
            if b.inputs[0]==perm.outputs[0]:
                b.inputs=b.inputs.copy()
                b.inputs[0]=perm.inputs[0]
                out=self.ts[b.outputs[0]]
                shape=list(out.shape)
                shape[-1],shape[-2]=shape[-2],shape[-1]
                out.shape=np.array(shape,np.int32)
                b.inputs[1]=self.tensor([len(shape)],T.INT32,shape)
            for user in self.ops:
                if user.inputs is not None and b.outputs[0] in user.inputs:
                    assert self.opcode(user)==B.BATCH_MATMUL and user.inputs[1]==b.outputs[0]
                    user.builtinOptions.adjY=True
        self.trim()

    def compact_linear(self):
        # W4 -> float DEQUANTIZE feeds a nonconstant FC fallback on CPU.
        # BatchMatMul can instead use XNNPACK with the same float operands.
        producers={i:o for o in self.ops for i in o.outputs}
        seq=[]
        for o in self.ops:
            if self.opcode(o)!=B.FULLY_CONNECTED:
                seq.append(o)
                continue
            x,w,b=o.inputs
            src=producers.get(w)
            if src is None or self.opcode(src)!=B.DEQUANTIZE or b<0:
                seq.append(o)
                continue
            out=o.outputs[0]
            rows=int(np.prod(self.ts[x].shape[:-1]))
            n,k=self.ts[w].shape
            def reshape(a,d):
                shape=self.ts[d].shape
                return self.op('RESHAPE',[a,self.tensor([len(shape)],T.INT32,shape)],d)
            if len(self.ts[x].shape)!=2:
                flat=self.tensor([rows,k])
                seq.append(reshape(x,flat))
                x=flat
            product=self.tensor([rows,n])
            mm=t.BatchMatMulOptionsT()
            mm.adjY=True
            seq.append(self.op('BATCH_MATMUL',[x,w],product,mm))
            add=t.AddOptionsT()
            add.fusedActivationFunction=o.builtinOptions.fusedActivationFunction
            result=out if len(self.ts[out].shape)==2 else self.tensor([rows,n])
            seq.append(self.op('ADD',[product,b],result,add))
            if result!=out: seq.append(reshape(result,out))
        self.ops[:]=seq

    def chunks(self):
        # Split only queries; every softmax still sees all keys and values.
        old=self.ops[:]
        for j in reversed(range(len(old))):
            a=old[j]
            if self.opcode(a)!=B.BATCH_MATMUL: continue
            shape=list(self.ts[a.outputs[0]].shape)
            if shape not in ([16,5184,5184],[16,2304,2304]): continue
            h,n,_=shape
            _,_,soft,_,values,last=old[j:j+6]
            assert self.opcode(soft)==B.SOFTMAX and self.opcode(last)==B.BATCH_MATMUL
            seq=[values]
            parts=[]
            size=self.tensor([3],T.INT32,[h,576,64])
            for start in range(0,n,576):
                q=self.tensor([h,576,64])
                offset=self.tensor([3],T.INT32,[0,start,0])
                seq.append(self.op('SLICE',[a.inputs[0],offset,size],q,t.SliceOptionsT()))
                logits=self.tensor([h,576,n])
                probs=self.tensor([h,576,n])
                part=self.tensor([h,576,64])
                for ref,inputs,out in [(a,[q,a.inputs[1]],logits),(soft,[logits],probs),
                                      (last,[probs,last.inputs[1]],part)]:
                    item=copy.deepcopy(ref)
                    item.inputs=np.array(inputs,np.int32)
                    item.outputs=np.array([out],np.int32)
                    seq.append(item)
                parts.append(part)
            opt=t.ConcatenationOptionsT()
            opt.axis=1
            seq.append(self.op('CONCATENATION',parts,last.outputs[0],opt))
            self.ops[j:j+6]=seq

def build(kind, mode, src, dest):
    from measure import FILES
    import shutil
    full=kind=='full'
    dest.mkdir(exist_ok=True,parents=True)
    for k,name in enumerate(FILES[kind]):
        if k==1 and full and mode=='native':
            shutil.copyfile(src/name,dest/name)
            continue
        model=Graph(src/name)
        if k==0:
            if mode=='fast': model.trunk(full)
            else: model.factor_tables(full,True)
            model.fold_transposes()
            if not full: model.chunks()
        if k==2: model.factor_tables(full,False)
        if not full: model.compact_linear()
        if mode in ('fast','balanced') and full and k!=2: model.w8()
        model.save(dest/name)
        del model
    for name in (['sam3_token_embed.bin','tokenizer/vocab.json','tokenizer/merges.txt'] if full
                 else ['tokenizer.json'])+['LICENSE']:
        (dest/name).parent.mkdir(exist_ok=True)
        shutil.copyfile(src/name,dest/name)

if __name__=='__main__':
    kind,mode,src,dest=sys.argv[1:]
    assert (mode in ('native','fast') and kind in ('compact','full')) or (kind=='full' and mode=='balanced')
    build(kind,mode,Path(src),Path(dest))
