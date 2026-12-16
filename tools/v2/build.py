import hashlib,json,subprocess,sys,urllib.request
from pathlib import Path
p=Path('v2-build'); p.mkdir(exist_ok=True)
base='https://github.com/Persie0/OnnxModels/releases/download/optimized-models-v1/'
img=json.load(open('tools/v2/image.json')); stem=json.load(open('tools/v2/stem.json')); source=p/'source';source.mkdir(exist_ok=True)
for item in img+stem:
 name=item['filename']; url=base+name
 if name=='GFPGANv1.4.onnx': url='https://github.com/neuralfulailtd/OnnxModel/releases/download/v1.0.0/GFPGANv1.4.onnx'
 subprocess.run(['curl','-fL','--retry','3',url,'-o',str(source/name)],check=True)
 assert hashlib.sha256((source/name).read_bytes()).hexdigest()==item['source_sha256'],name
out=p/'out';out.mkdir(exist_ok=True)
subprocess.run([sys.executable,'tools/v2/image.py','--source',str(source),'--output',str(p/'compact')],check=True)
for item in img:
 name=item['filename']
 if name=='anime4xhigh_t128_fp32.onnx': subprocess.run([sys.executable,'tools/v2/lossless.py',str(source/name),str(out/name)],check=True)
 elif name=='GFPGANv1.4.onnx': subprocess.run([sys.executable,'tools/v2/face.py','--source',str(source/name),'--output',str(out/name),'--report',str(p/'face-report.json')],check=True)
 else: (out/name).write_bytes((p/'compact/fp16'/name).read_bytes())
subprocess.run([sys.executable,'tools/v2/stem.py','--input',str(source/stem[0]['filename']),'--output',str(out/stem[0]['filename']),'--expected-sha256',stem[0]['source_sha256']],check=True)
for item in img+stem:
 f=out/item['filename']; assert f.stat().st_size==item['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256'],item['filename']
print('All 18 artifacts match expected sizes and hashes')
