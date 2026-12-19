"""Fetch only the published LiteRT artifacts and evaluation slice. Verify before use."""
from pathlib import Path
import hashlib, subprocess, sys
FULL='https://huggingface.co/mlboydaisuke/SAM3-LiteRT/resolve/7837484b63e70384c74906f8eda4f90f1c829a96/'
COMPACT='https://huggingface.co/tepirale/sam3-LiteRT/resolve/c1f88e93b273743513f28d1cd35379fecdaa5063/'
DATA='https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip'
HASHES={
'full':{
'sam3_vision.tflite':'ec67cd249634dac82b8d54f71d19081f35805b2d1352d6e4ef2fef804a341cab',
'sam3_text.tflite':'9fd12dc4dc9b61d78c8b46337d5b83702e590eabf1e75eb49453fabb5a35143e',
'sam3_head.tflite':'a178a77caeca416ede15edae85603418052d8a79389a095c63548bf8e801e6a0',
'sam3_token_embed.bin':'ec41288e6dc55129441cf933f7646daff180d6e34495e833b71f3dabd7b1a4c7',
'tokenizer/vocab.json':'5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363',
'tokenizer/merges.txt':'9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a'},
'compact':{
'vision_encoder_w4.tflite':'6062bcb39109c4b51d280eb6127b285821136f34e6978bed20613429d0ec8d73',
'text_encoder_w4.tflite':'e3292f485accba24e2f9985241a3d907b78a2063f7b95ffe516bb036e2b69a08',
'prompt_decoder_w4.tflite':'8bc25ac2f2c8820a6f5b5ae7ede4e5f66cbaa8a16aff3dffa7d152bf46ef90c7',
'tokenizer.json':'0e5a138f731ca8e2f4c3568ea96f01c06f46ad62f12d5cc1421172ecab122b26'}}
def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def download(url,file,sha):
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists() or digest(file)!=sha:
        subprocess.run(['curl','-fsSL','--retry','4','--retry-all-errors','--max-time','1200',
                        '--proto','=https',url,'-o',str(file)],check=True)
    if digest(file)!=sha: raise ValueError(f'Checksum failed: {file}')
    print(file,file.stat().st_size,sha,flush=True)
if __name__=='__main__':
    kind=sys.argv[1]
    root=Path('original')
    download(FULL+'LICENSE',root/'LICENSE','4dea99bfaa016e21bc860d73f344236bd1e5c4977d1a9a8fd32f822b500ae1be')
    for name,sha in HASHES[kind].items():
        download((FULL if kind=='full' else COMPACT)+name,root/name,sha)
    download(DATA,Path('coco.zip'),'8219f78b7d5ec2a164b2f8bca873918c34d275bc94e3bd87cf01b15d97fe1cad')
