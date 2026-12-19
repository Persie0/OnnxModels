"""Paired CPU benchmark on a fixed slice of COCO128-seg, no training or calibration."""
import json, sys, time, zipfile, io, platform, resource
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from ai_edge_litert.interpreter import Interpreter
import ai_edge_litert

CASES = [(42,16,'dog'), (25,23,'giraffe'), (71,2,'car'), (36,0,'person'),
         (9,45,'bowl'), (73,3,'motorcycle'), (81,4,'airplane'), (49,17,'horse'),
         (77,36,'skateboard'), (164,39,'bottle'), (143,14,'bird'), (34,22,'elephant'),
         (64,11,'stop sign'), (74,1,'bicycle'), (61,20,'cow'), (149,33,'kite')]
FILES = {'compact': ('vision_encoder_w4.tflite','text_encoder_w4.tflite','prompt_decoder_w4.tflite'),
         'full': ('sam3_vision.tflite','sam3_text.tflite','sam3_head.tflite')}

def ids(root, prompt, full):
    if full:
        vocab = json.loads((root/'tokenizer/vocab.json').read_text())
        merges = (root/'tokenizer/merges.txt').read_text().splitlines()
        merges = [x for x in merges if x and not x.startswith('#version')]
    else:
        model = json.loads((root/'tokenizer.json').read_text())['model']
        vocab, merges = model['vocab'], model['merges']
    rank = {tuple(p.split() if isinstance(p,str) else p):i for i,p in enumerate(merges)}
    tokens = [49406]
    for word in prompt.split():  # These evaluation prompts are lowercase ASCII words.
        parts = list(word)
        parts[-1] += '</w>'
        while len(parts)>1:
            pair = min(zip(parts,parts[1:]),key=lambda k:rank.get(k,1e9))
            if pair not in rank: break
            j = 0
            while j+1<len(parts):
                if tuple(parts[j:j+2])==pair: parts[j:j+2]=[''.join(pair)]
                j += 1
        tokens.extend(vocab[p] for p in parts)
    tokens.append(49407)
    return np.array([tokens + [0]*(32-len(tokens))],np.int32)

def sample(z,n,c):
    name = f'train2017/{n:012d}'
    image = Image.open(io.BytesIO(z.read('coco128-seg/images/'+name+'.jpg')))
    x = np.asarray(image.convert('RGB').resize((1008,1008),Image.Resampling.BILINEAR),np.float32)
    masks=[]
    for line in z.read('coco128-seg/labels/'+name+'.txt').decode().splitlines():
        label,*points=line.split()
        if int(label)!=c: continue
        mask=Image.new('1',(288,288))
        ImageDraw.Draw(mask).polygon((np.array(points,float)*287).round().astype(int).tolist(),fill=1)
        masks.append(np.asarray(mask))
    return np.ascontiguousarray((x.transpose(2,0,1)[None]/127.5)-1),np.stack(masks)

def run(kind, root, dataset, dest, limit):
    t=time.perf_counter
    z=zipfile.ZipFile(dataset)
    start=t()
    models=[Interpreter(model_path=str(root/p),num_threads=4) for p in FILES[kind]]
    for model in models: model.allocate_tensors()
    call=[m.get_signature_runner() for m in models]
    full=kind=='full'
    if full: table=np.memmap(root/'sam3_token_embed.bin',np.float16,'r',shape=(49408,1024))
    report=dict(kind=kind,platform=platform.platform(),litert=ai_edge_litert.__version__,
                load_s=t()-start,threads=4,rows=[])
    print('loaded',kind,report['load_s'],flush=True)
    for n,c,prompt in CASES[:limit]:
        x,gt=sample(z,n,c)
        tok=ids(root,prompt,full)
        att=(tok!=0).astype(np.int32)
        start=t()
        f=call[0](**({'args_0':x} if full else {'pixel_values':x}))
        vision=t()
        if full:
            emb=call[1](args_0=table[tok].astype(np.float32))['output_0']
            text=t()
            packed=np.concatenate([f['output_0'],emb,(1-att).astype(np.float32)],axis=1)
            y=call[2](args_0=packed)['output_0'].ravel()
            scores,presence,masks=y[:200],y[1000],y[1001:].reshape(200,288,288)
            del packed
        else:
            emb=call[1](input_ids=np.where(att,tok,np.int32(49407)),attention_mask=att)['output_0']
            text=t()
            y=call[2](attention_mask=att,text_features=emb,
                      **{f'fpn_hidden_state_{k}':f[f'output_{k}'] for k in range(3)})
            scores,presence,masks=y['output_2'][0],y['output_3'].item(),y['output_0'][0]
        end=t()
        if not all(np.isfinite(v).all() for v in (scores,presence,masks,emb,*f.values())):
            raise ValueError('Nonfinite output')
        prob=1/(1+np.exp(-scores.astype(float)))/(1+np.exp(-float(presence)))
        selected=masks[prob>=.5]>0
        pred=selected.any(0)
        truth=gt.any(0)
        row=dict(image=n,prompt=prompt,objects=len(gt),detections=len(selected),
                 iou=float((pred&truth).sum()/(pred|truth).sum()),peak_score=float(prob.max()),
                 vision_s=vision-start,text_s=text-vision,head_s=end-text,total_s=end-start)
        for threshold in (.3,.2):
            lo=masks[prob>=threshold]>0
            union=lo.any(0)
            row[f'iou_at_{threshold}']=float((truth&union).sum()/(truth|union).sum())
            row[f'detections_at_{threshold}']=len(lo)
        print(n,prompt,'IoU %.3f, count %d/%d, %.3f s'%(
            row['iou'],len(selected),len(gt),end-start),flush=True)
        report['rows'].append(row)
        report['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        dest.write_text(json.dumps(report,indent=2)+'\n')
        del f, masks, scores, y, selected
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),int(sys.argv[5]))
