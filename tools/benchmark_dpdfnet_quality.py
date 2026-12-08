"""Paired VoiceBank+DEMAND test subset, same 16 kHz evaluation for all models.
Also report full-band SI-SDR at 48 kHz, including bandwidth loss for 16 kHz.
Five 10ms hops of delay are removed exactly as in the app native file engine.
No per-clip alignment search or loudness normalization after enhancement.
"""
from pathlib import Path
import csv
import json
import random
import zipfile
import io
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from pesq import pesq
from pystoi import stoi
from fast_dpdfnet import FastDPDFNet
from benchmark_fast_dpdfnet import frame_runner, bt_runner

MODELS = [
    ("Baseline original FP32", "baseline.onnx",16000,False),
    ("Baseline T1 FP32", "dpdfnet_baseline_t1_fp32.onnx",16000,False),
    ("Baseline T1 INT8", "dpdfnet_baseline_t1_qint8.onnx",16000,False),
    ("Baseline BT FP32", "dpdfnet_baseline_bt_fp32.onnx",16000,True),
    ("Baseline BT INT8", "dpdfnet_baseline_bt_t10_qint8.onnx",16000,True),
    ("DPDFNet8 original FP32", "dpdfnet8.onnx",16000,False),
    ("HR original FP32", "hr.onnx",48000,False),
    ("HR T1 FP32", "dpdfnet2_48khz_hr_t1_fp32.onnx",48000,False),
    ("HR T1 INT8", "dpdfnet2_48khz_hr_t1_qint8.onnx",48000,False),
]
def si_sdr(ref, est):
    a = ref.astype(np.float64); b = est.astype(np.float64)
    a -= a.mean(); b -= b.mean()
    target = a * (np.dot(a,b)/(np.dot(a,a)+1e-20))
    return float(10*np.log10((np.dot(target,target)+1e-20)/(np.sum((b-target)**2)+1e-20)))

def read(z,name):
    x,sr=sf.read(io.BytesIO(z.read(name)),dtype="float32")
    assert sr==48000 and x.ndim==1
    return x

def wavs(z):
    return {Path(n).name:n for n in z.namelist() if n.lower().endswith(".wav") and not Path(n).name.startswith("._")}

def main():
    clean_zip=zipfile.ZipFile("clean.zip")
    noisy_zip=zipfile.ZipFile("noisy.zip")
    clean, noisy=wavs(clean_zip),wavs(noisy_zip)
    assert set(clean)==set(noisy) and len(clean)>=800, (len(clean),len(noisy))
    groups={}
    for name in sorted(clean):
        groups.setdefault(name.split("_")[0],[]).append(name)
    rng=random.Random(42)
    chosen=sorted(name for names in groups.values() for name in rng.sample(names,min(12,len(names))))
    assert len(chosen)==24, (len(chosen),list(groups))
    rows=[]
    for name in chosen:
        c48,n48=read(clean_zip,clean[name]),read(noisy_zip,noisy[name])
        assert len(c48)==len(n48)
        c16=resample_poly(c48,1,3)
        n16=resample_poly(n48,1,3)
        def record(label,out48,out16):
            out48=out48[:len(c48)]; out16=out16[:len(c16)]
            assert len(out48)==len(c48) and len(out16)==len(c16)
            assert np.isfinite(out16).all() and np.isfinite(out48).all()
            rows.append(dict(clip=name,model=label,
                pesq_wb=float(pesq(16000,c16,out16,"wb")),
                stoi=float(stoi(c16,out16,16000,extended=False)),
                si_sdr_16k=si_sdr(c16,out16),
                si_sdr_48k=si_sdr(c48,out48)))
        record("Noisy input",n48,n16)
        for label,filename,rate,bt in MODELS:
            x=n16 if rate==16000 else n48
            hop=rate//100
            # zero pad final partial frame and lookahead; BT INT8 fixed 10-frame blocks
            block=hop*(10 if bt else 1)
            length=((len(x)+5*hop+block-1)//block)*block
            padded=np.pad(x,(0,length-len(x))).astype(np.float32)
            p=Path("models")/filename
            y=(bt_runner(p,padded) if bt else frame_runner(p,rate,padded))()
            y=y[5*hop:5*hop+len(x)]
            if rate==16000:
                record(label,resample_poly(y,3,1),y)
            else:
                record(label,y,resample_poly(y,1,3))
        print("CLIP "+name+" done",flush=True)
    out=Path("quality-results");out.mkdir(exist_ok=True)
    with (out/"per_clip.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    metrics=["pesq_wb","stoi","si_sdr_16k","si_sdr_48k"]
    summary=[]
    for label in ["Noisy input"]+[m[0] for m in MODELS]:
        items=[r for r in rows if r["model"]==label]
        row={"model":label,"clips":len(items)}
        for key in metrics:
            row[key]=round(float(np.mean([r[key] for r in items])),5)
        summary.append(row)
        print("QUALITY "+json.dumps(row),flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    (out/"manifest.txt").write_text("\n".join(chosen)+"\n")

if __name__=="__main__":
    main()
