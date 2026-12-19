"""Export the EV-M image student only. No replacement tokenizer or text model."""
import hashlib
from pathlib import Path
import subprocess
import onnx
from onnxsim import simplify

URL='https://huggingface.co/xuckless/pixl-efficientsam3-onnx/resolve/7e9f0f6857d8cdf22c3baabd41e04750defa59c9/efficientsam3_ev_m_image_encoder.onnx'
SHA='2ed08306579138120dbf9f1110fd31784d1c20fe1b67fa2187a0a2a6d7c82729'

def export():
    src=Path('vision.onnx')
    subprocess.run(['curl','-fsSL','--retry','4','--proto','=https',URL,'-o',str(src)],check=True)
    assert hashlib.sha256(src.read_bytes()).hexdigest()==SHA
    model=onnx.load(src)
    # The original LiteRT heads already carry their own positional data.
    assert [v.name for v in model.graph.output[:3]]==['fpn_0','fpn_1','fpn_2']
    del model.graph.output[3:]
    for i,v in enumerate(model.graph.output):
        for d,a in zip(v.type.tensor_type.shape.dim,[1,256,288>>i,288>>i]):
            d.dim_value=a
    model,ok=simplify(model,check_n=0)
    assert ok
    onnx.save(model,'student.onnx')

if __name__=='__main__': export()
