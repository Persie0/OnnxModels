"""Export, validate and benchmark the FP32/INT8 Fast DPDFNet family.

All timings are single-stream, single ORT CPU thread, median of three warm
runs, including STFT, normalization, inference and overlap-add, excluding model
loading. Quantized models use selective dynamic QInt8, not all-INT8 inference.
"""
from pathlib import Path
import csv
import json
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
from fast_dpdfnet import FastDPDFNet, export_batched_baseline, optimize_t1_onnx
from fast_dpdfnet.dsp import make_vorbis_window

OUT = Path("output")
OUT.mkdir(exist_ok=True)
DURATION = 6


def make_audio(rate):
    rng = np.random.default_rng(42)
    t = np.arange(rate*DURATION, dtype=np.float32)/rate
    env = (np.sin(2*np.pi*0.6*t)>-0.1)*(0.5+0.5*np.sin(2*np.pi*3.2*t)**2)
    f0 = 140 + 25*np.sin(2*np.pi*1.1*t)
    phase = 2*np.pi*np.cumsum(f0)/rate
    voice = sum(np.sin(k*phase)/k for k in range(1,10))
    voice = 0.45*env*voice/np.max(np.abs(voice))
    # Add broadband noise at each model's native rate.
    return np.clip(voice+rng.normal(0,0.04,len(t)), -0.99,0.99).astype(np.float32)


def frame_runner(path, rate, x):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    m = sess.get_modelmeta().custom_metadata_map
    initial = np.zeros(int(m["state_size"]),np.float32)
    erb = np.fromstring(m["erb_norm_init"],sep=",",dtype=np.float32)
    spec = np.fromstring(m["spec_norm_init"],sep=",",dtype=np.float32)
    initial[:len(erb)] = erb
    initial[len(erb):len(erb)+len(spec)] = spec
    hop = rate//100
    n_fft = hop*2
    win = make_vorbis_window(n_fft)
    padded = np.pad(x,(hop,0))
    def run():
        st = initial.copy()
        ola = np.zeros(len(x)+hop,np.float32)
        for pos in range(0,len(x),hop):
            z = np.fft.rfft(padded[pos:pos+n_fft]*win)
            f = np.stack((z.real,z.imag),axis=-1).astype(np.float32)[None,None]
            y,st = sess.run(["spec_e","state_out"],{"spec":f,"state_in":st})
            v = y.reshape(hop+1,2)
            td = np.fft.irfft(v[:,0]+1j*v[:,1],n=n_fft).astype(np.float32)*win
            ola[pos:pos+n_fft] += td
        return ola[:len(x)]
    return run


def bt_runner(path,x):
    engine = FastDPDFNet(path,intra_op_threads=1)
    def run():
        st = engine.create_stream()
        return np.concatenate([engine.process_chunk(x[i:i+1600],st,sample_rate=16000)
                               for i in range(0,len(x),1600)])
    return run


def bench(run):
    y = run()
    assert np.isfinite(y).all()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        y = run()
        times.append(time.perf_counter()-start)
    return statistics.median(times), y


def main():
    base = Path("baseline.onnx")
    hr = Path("hr.onnx")
    old = Path("dpdfnet8.onnx")
    # Keep the existing released FP32 graphs byte-for-byte; export new variants.
    t1 = OUT/"dpdfnet_baseline_t1_fp32.onnx"
    t1q = OUT/"dpdfnet_baseline_t1_qint8.onnx"
    bt = OUT/"dpdfnet_baseline_bt_fp32.onnx"
    btq = OUT/"dpdfnet_baseline_bt_t10_qint8.onnx"
    hrt1 = OUT/"dpdfnet2_48khz_hr_t1_fp32.onnx"
    hrq = OUT/"dpdfnet2_48khz_hr_t1_qint8.onnx"
    optimize_t1_onnx(base,t1,quantize_qint8=False)
    optimize_t1_onnx(base,t1q,quantize_qint8=True)
    export_batched_baseline(base,btq,pad8_simd=True,fixed_t_qint8=10)
    optimize_t1_onnx(hr,hrq,quantize_qint8=True)
    for p in (t1,t1q,bt,btq,hrt1,hrq):
        onnx.checker.check_model(str(p))
    rows = []
    for rate, family, original, variants in [
        (16000,"16 kHz baseline",base,[
            ("Original FP32",base,False,False),
            ("T1 FP32",t1,False,False),("T1 INT8",t1q,False,True),
            ("BT FP32 (100 ms)",bt,True,False),("BT INT8 (100 ms)",btq,True,True),
        ]),
        (48000,"48 kHz HR",hr,[
            ("Original FP32",hr,False,False),
            ("T1 FP32",hrt1,False,False),("T1 INT8",hrq,False,True),
        ]),
        (16000,"16 kHz DPDFNet8",old,[("Previous app FP32",old,False,False)])
    ]:
        x = make_audio(rate)
        for label,p,is_bt,is_int in variants:
            run = bt_runner(p,x) if is_bt else frame_runner(p,rate,x)
            elapsed,y = bench(run)
            if p==original:
                ref, ref_time = y,elapsed
            assert y.shape==ref.shape
            error = float(np.max(np.abs(y-ref)))
            mse = float(np.sum((y-ref).astype(np.float64)**2))
            snr = float(10*np.log10(float(np.sum(ref.astype(np.float64)**2))/max(mse,1e-30)))
            if p!=original:
                if is_int:
                    assert snr>25, (str(p),snr)
                else:
                    assert error<5e-5, (str(p),error)
            row = dict(family=family,variant=label,file=p.name,bytes=p.stat().st_size,
                       elapsed_seconds=round(elapsed,6),realtime=round(DURATION/elapsed,3),
                       speedup=round(ref_time/elapsed,3),max_abs_error=round(error,9),
                       parity_snr_db=round(snr,2) if p!=original else None)
            rows.append(row)
            print("RESULT "+json.dumps(row),flush=True)
    (OUT/"benchmark.json").write_text(json.dumps(rows,indent=2)+"\n")
    with (OUT/"benchmark.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
