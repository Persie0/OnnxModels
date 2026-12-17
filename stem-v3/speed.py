#!/usr/bin/env python3
"""Paired single-window latency benchmark for five-output fixed TFLite models."""
import argparse
import json
import statistics
import time

import numpy as np
import tensorflow as tf

STEMS = {
    "vocals": "strided_slice_18",
    "drums": "strided_slice_38",
    "bass": "strided_slice_48",
    "piano": "strided_slice_28",
    "other": "strided_slice_58",
}


def load(path):
    it = tf.lite.Interpreter(model_path=path, num_threads=4)
    it.allocate_tensors()
    ins, outs = it.get_input_details(), it.get_output_details()
    if len(ins) != 1:
        raise ValueError(f'{path}: expected one input, got {len(ins)}')
    d = ins[0]
    shape = tuple(int(x) for x in d['shape'])
    if len(shape) != 2 or shape[1] != 2:
        raise ValueError(f'{path}: expected input [frames,2], got {shape}')
    byname = {x['name']: x for x in outs}
    missing = set(STEMS.values()) - byname.keys()
    if missing:
        raise ValueError(f'{path}: missing stem outputs {sorted(missing)}; got {list(byname)}')
    if len(outs) != 5:
        raise ValueError(f'{path}: expected five outputs, got {len(outs)}')
    if d['dtype'] != np.float32 or any(x['dtype'] != np.float32 for x in outs):
        raise ValueError(f'{path}: all input/output tensors must be float32')
    t = np.arange(shape[0], dtype=np.float32) / np.float32(44100)
    pcm = np.stack((.2*np.sin(2*np.pi*220*t)+.06*np.sin(2*np.pi*440*t),
                    .17*np.sin(2*np.pi*293.66*t+.3)+.04*np.sin(2*np.pi*587.33*t)), axis=1).astype(np.float32)
    return {'path':path, 'it':it, 'input':d, 'outputs':byname, 'frames':shape[0], 'pcm':pcm}


def invoke(m):
    it=m['it']; it.set_tensor(m['input']['index'],m['pcm']); it.invoke()
    result={}
    for stem,name in STEMS.items():
        value=it.get_tensor(m['outputs'][name]['index'])
        if value.shape != m['pcm'].shape:
            raise ValueError(f"{m['path']} {stem}: expected {m['pcm'].shape}, got {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"{m['path']} {stem}: output contains non-finite values")
        result[stem]=value
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v2',required=True); p.add_argument('--v3',required=True)
    a=p.parse_args()
    models={'v2':load(a.v2),'v3':load(a.v3)}
    # Each model gets one unmeasured warmup invocation.
    for m in models.values(): invoke(m)
    times={'v2':[],'v3':[]}
    for pair in range(5):
        order=('v2','v3') if pair%2==0 else ('v3','v2')
        for name in order:
            start=time.perf_counter(); invoke(models[name]); times[name].append(time.perf_counter()-start)
    report={'sample_rate':44100,'threads':4,'warmups_per_model':1,'alternating_pairs':5,
      'pcm':'same deterministic synthetic stereo float32 signal', 'models':{}}
    for name,m in models.items():
        report['models'][name]={'path':m['path'],'window_frames':m['frames'],'window_seconds':m['frames']/44100,
          'raw_seconds':times[name],'median_seconds':statistics.median(times[name]),
          'windows_per_second':1/statistics.median(times[name])}
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
