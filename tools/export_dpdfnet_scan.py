"""Experimental single-stream ONNX Scan wrapper for stateful DPDFNet.

This preserves the existing DPRNN frame graph, but moves the frame loop into
ORT. It is not the vectorized BT exporter and may not improve performance.
"""
import copy
import statistics
import sys
import time

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort


def export(source, destination):
    model = onnx.load(source)
    graph = model.graph
    inputs = {x.name: x for x in graph.input}
    outputs = {x.name: x for x in graph.output}
    assert set(inputs) == {"spec", "state_in"}
    assert set(outputs) == {"spec_e", "state_out"}
    body = copy.deepcopy(graph)
    del body.input[:]
    body.input.extend([inputs["state_in"], inputs["spec"]])
    del body.output[:]
    body.output.extend([outputs["state_out"], outputs["spec_e"]])
    spec_shape = [d.dim_value for d in inputs["spec"].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in outputs["spec_e"].type.tensor_type.shape.dim]
    assert spec_shape == [1, 1, 481, 2]
    assert all(v > 0 for v in out_shape)
    seq_input = helper.make_tensor_value_info("spec_sequence", TensorProto.FLOAT, ["T", *spec_shape])
    seq_output = helper.make_tensor_value_info("spec_e_sequence", TensorProto.FLOAT, ["T", *out_shape])
    scan = helper.make_node("Scan", ["state_in", "spec_sequence"],
                            ["state_out", "spec_e_sequence"], body=body, num_scan_inputs=1)
    new_graph = helper.make_graph([scan], "dpdfnet_48khz_scan",
                                  [inputs["state_in"], seq_input],
                                  [outputs["state_out"], seq_output])
    model.graph.CopyFrom(new_graph)
    p = model.metadata_props.add()
    p.key, p.value = "fast_dpdfnet_format", "scan_t1_experimental"
    onnx.checker.check_model(model)
    onnx.save(model, destination)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def initial_state(sess):
    meta = sess.get_modelmeta().custom_metadata_map
    state = np.zeros(int(meta["state_size"]), np.float32)
    erb = np.fromstring(meta["erb_norm_init"], sep=",", dtype=np.float32)
    spec = np.fromstring(meta["spec_norm_init"], sep=",", dtype=np.float32)
    state[:len(erb)] = erb
    state[len(erb):len(erb)+len(spec)] = spec
    return state


def run(sess, frames, chunk, scanned):
    st = initial_state(sess)
    out = []
    for pos in range(0, len(frames), chunk):
        if scanned:
            st, y = sess.run(["state_out", "spec_e_sequence"],
                             {"state_in": st, "spec_sequence": frames[pos:pos+chunk]})
            out.extend(y)
        else:
            for x in frames[pos:pos+chunk]:
                y, st = sess.run(["spec_e", "state_out"], {"spec": x, "state_in": st})
                out.append(y)
    return np.stack(out), st


def main():
    original, t1, destination = sys.argv[1:]
    export(t1, destination)
    a, b, c = map(session, [original, t1, destination])
    rng = np.random.default_rng(42)
    # Valid FFT spectra from deterministic noisy harmonic audio.
    sample_rate = 48000
    t = np.arange(481 * 1000, dtype=np.float32) / sample_rate
    pcm = (0.25 * np.sin(2*np.pi*187*t) + 0.06*rng.normal(size=len(t))).astype(np.float32)
    window = np.sin(np.pi/2*np.sin(np.pi*(np.arange(960)+0.5)/960)**2)
    frames = np.stack([np.fft.rfft(pcm[i:i+960]*window) for i in range(0, len(pcm)-960, 480)])
    frames = np.stack([frames.real, frames.imag], axis=-1).astype(np.float32)[:, None, None]
    ref, state_ref = run(a, frames, 1, False)
    for name, sess, scanned, chunk in [("original", a, False, 1), ("T1 FP32", b, False, 1),
                                       ("Scan T=1", c, True, 1), ("Scan T=10", c, True, 10),
                                       ("Scan T=50", c, True, 50)]:
        got, st = run(sess, frames, chunk, scanned)
        diff = float(np.max(np.abs(got-ref)))
        assert np.isfinite(got).all() and diff < 2e-4, (name, diff)
        # Compare recurrent state against the same optimized T1 graph.
        if scanned:
            _, state_t1 = run(b, frames, 1, False)
            np.testing.assert_allclose(st, state_t1, atol=1e-5, rtol=1e-5)
        times = []
        for _ in range(3):
            start = time.perf_counter()
            run(sess, frames, chunk, scanned)
            times.append(time.perf_counter()-start)
        elapsed = statistics.median(times)
        print(f"{name}: {elapsed:.3f}s for {len(frames)/100:.2f}s audio; {len(frames)/100/elapsed:.2f}x real-time; max error {diff:.3g}", flush=True)


if __name__ == "__main__":
    main()
