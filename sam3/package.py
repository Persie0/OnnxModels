"""Check the model contracts and write standard ZIPs with notices and hashes."""
from pathlib import Path
import json, sys, zipfile
from ai_edge_litert.interpreter import Interpreter
from fetch import digest, FULL, COMPACT, HASHES

def contract(path):
    model=Interpreter(model_path=str(path),num_threads=1)
    tensors=model.get_input_details()+model.get_output_details()
    return (model.get_signature_list(),
            [(x['name'],x['shape'].tolist(),str(x['dtype'])) for x in tensors])

def package(kind,mode,src,root,output):
    output.mkdir(exist_ok=True,parents=True)
    label=f'sam3-{kind}-{mode}'
    name=label+'.zip'
    files=[]
    for f in sorted([*HASHES[kind],'LICENSE']):
        path=root/f
        if path.suffix=='.tflite':
            if contract(path)!=contract(src/f): raise ValueError(f'Changed ABI: {path}')
        elif digest(path)!=digest(src/f): raise ValueError(f'Changed auxiliary file: {path}')
        files.append(dict(file=f,bytes=path.stat().st_size,sha256=digest(path),
                          original_bytes=(src/f).stat().st_size,original_sha256=digest(src/f)))
    meta=dict(family=kind,mode=mode,files=files,archive=name)
    (root/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    notice=('Built with SAM. SAM Materials © Meta Platforms. The included SAM License applies.\n'
            'Unofficial LiteRT graph modifications by the OnnxModels project.\n'
            'Upstream: '+(FULL if kind=='full' else COMPACT)+'\n'
            'Original model: https://github.com/facebookresearch/sam3\n'
            'License source: '+FULL+'LICENSE\n'
            'Native keeps weights and 1008x1008 processing. Fast uses a 672x672 trunk and restores\n'
            'the original feature grid. Full Fast and Full Balanced store matrix weights as INT8.\n'
            'Keep all files from this pack together. See manifest.json for integrity metadata.\n')
    if mode=='evm':
        notice += (
            'This EV-M edition replaces only the image network with a distilled EfficientViT-B1.\n'
            'FP16 convolution storage. FP32 inputs, activations and outputs.\n'
            'Compact retains the W4 text encoder and decoder. Full uses the Balanced text encoder.\n'
            'EfficientSAM3 by Simon Zeng et al., https://github.com/SimonZeng7108/efficientsam3\n'
            'EfficientViT by MIT HAN Lab, https://github.com/mit-han-lab/efficientvit\n'
            'Checkpoint: https://huggingface.co/Simon7108528/EfficientSAM3/tree/85b05896928f974e308f889d7ccb2eefc069de98/efficientsam3_ft\n'
            'Image graph exported by PIXL, https://huggingface.co/xuckless/pixl-efficientsam3-onnx/tree/7e9f0f6857d8cdf22c3baabd41e04750defa59c9\n'
            'Unofficial conversion. Accuracy can drop substantially, particularly at high confidence.\n')
    (root/'NOTICE.txt').write_text(notice)
    with zipfile.ZipFile(output/name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(root.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(root))
    meta.update(archive_bytes=(output/name).stat().st_size,archive_sha256=digest(output/name))
    (output/(label+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(label,sum(f['bytes'] for f in files),meta['archive_bytes'],meta['archive_sha256'],flush=True)
if __name__=='__main__':
    kind,mode=sys.argv[1:]
    package(kind,mode,Path('original'),Path(mode),Path('dist'))
