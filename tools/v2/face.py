#!/usr/bin/env python3
"""Store large private GFPGAN float weights as FP16 with explicit FP32 Casts."""

import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

EXPECTED = "cd7311b8d9e13cdb1e208b12363182da58c7bf45e26d1aa67bbeac4751aae92e"
CACHE_KEY = "gfpgan-fp16-storage-cast-f32-v1"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def graph_signature(model):
    return [(v.name, v.type.SerializeToString()) for v in model.graph.input], [
        (v.name, v.type.SerializeToString()) for v in model.graph.output
    ]


def optimize(src, dst):
    m = onnx.load(src)
    original_signature = graph_signature(m)
    if [(x.domain, x.version) for x in m.opset_import] != [("", 11)]:
        raise ValueError("expected exactly ONNX opset 11")
    graph = m.graph
    public = {v.name for v in graph.input}
    initializers = {i.name: i for i in graph.initializer}
    sizes = {n: sum(1 for x in graph.node if n in x.input) for n in initializers}
    casts = []
    new = []
    converted = []
    nbytes = 0
    maxerr = 0.0
    for t in graph.initializer:
        if (
            t.data_type == TensorProto.FLOAT
            and sizes[t.name] > 0
            and t.name not in public
            and len(t.raw_data) >= 4096
        ):
            a = numpy_helper.to_array(t)
            with np.errstate(over="ignore", invalid="ignore"):
                h = a.astype(np.float16)
            if not np.isfinite(h).all():
                raise ValueError(f"FP16 conversion overflow in initializer {t.name}")
            err = float(np.max(np.abs(a - h.astype(np.float32)))) if a.size else 0.0
            maxerr = max(maxerr, err)
            fp16_name = t.name + "__fp16_storage"
            new.append(numpy_helper.from_array(h, name=fp16_name))
            casts.append(
                helper.make_node(
                    "Cast",
                    [fp16_name],
                    [t.name],
                    name=t.name + "__restore_fp32",
                    to=TensorProto.FLOAT,
                )
            )
            converted.append(
                {"name": t.name, "bytes": len(t.raw_data), "max_abs_weight_error": err}
            )
            nbytes += len(t.raw_data)
        else:
            new.append(t)
    del graph.initializer[:]
    graph.initializer.extend(new)
    # Casts emit the original initializer names before any consuming nodes.
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts)
    graph.node.extend(nodes)
    onnx.checker.check_model(m)
    if graph_signature(m) != original_signature:
        raise ValueError("optimization changed model input/output signature")
    onnx.save(m, dst)
    return {
        "converted_count": len(converted),
        "converted_fp32_bytes": nbytes,
        "weight_max_abs_error": maxerr,
        "converted": converted,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--image", help="optional RGB image path; resized to 512 square")
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    src = Path(a.source)
    dst = Path(a.output)
    report_path = Path(a.report)
    paths = [src.resolve(), dst.resolve(), report_path.resolve()]
    if len(set(paths)) != len(paths):
        raise SystemExit("source, output, and report paths must be distinct")
    if a.image and Path(a.image).resolve() in set(paths):
        raise SystemExit("image path must differ from source, output, and report")
    source_sha = sha(src)
    if source_sha != EXPECTED:
        raise SystemExit(f"source SHA mismatch: {source_sha}")
    started = time.time()
    info = optimize(src, dst)
    # Synthetic deterministic RGB pattern plus public image if supplied. Input convention is RGB [0,1] -> [-1,1].
    y, x = np.mgrid[0:512, 0:512]
    rgb = np.stack([(x % 256), (y % 256), ((x // 2 + y // 3) % 256)], axis=-1).astype(
        np.uint8
    )
    samples = {"synthetic_rgb_pattern": rgb}
    if a.image:
        from PIL import Image

        samples["image_rgb"] = np.asarray(
            Image.open(a.image).convert("RGB").resize((512, 512))
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # sequential session creation/inference keeps peak RAM lower
    results = []
    for name, im in samples.items():
        inp = (im.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        ss = []
        for path in (str(src), str(dst)):
            t = time.perf_counter()
            sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            create = time.perf_counter() - t
            t = time.perf_counter()
            out = sess.run(None, {sess.get_inputs()[0].name: inp})[0]
            infer = time.perf_counter() - t
            ss.append((out, create, infer))
            del sess
        base, opt = ss[0][0], ss[1][0]
        if not np.isfinite(base).all() or not np.isfinite(opt).all():
            raise ValueError(f"non-finite model output for sample {name}")
        diff = opt.astype(np.float64) - base.astype(np.float64)
        if not np.isfinite(diff).all():
            raise ValueError(f"output difference overflow for sample {name}")
        # GFPGAN output is [-1,1]; clip then map to uint8 for display PSNR.
        b8 = (
            np.clip((base[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255)
            .round()
            .astype(np.uint8)
        )
        o8 = (
            np.clip((opt[0].transpose(1, 2, 0) + 1) * 127.5, 0, 255)
            .round()
            .astype(np.uint8)
        )
        mse = np.mean((b8.astype(np.float64) - o8.astype(np.float64)) ** 2)
        psnr = None if mse == 0 else float(10 * np.log10(255**2 / mse))
        results.append(
            {
                "sample": name,
                "finite_source": bool(np.isfinite(base).all()),
                "finite_optimized": bool(np.isfinite(opt).all()),
                "raw_max_abs_error": float(np.max(np.abs(diff))),
                "raw_rmse": float(np.sqrt(np.mean(diff**2))),
                "clipped_uint8_psnr_db": psnr,
                "source_create_s": ss[0][1],
                "optimized_create_s": ss[1][1],
                "source_inference_s": ss[0][2],
                "optimized_inference_s": ss[1][2],
            }
        )
    report = {
        "cache_key": CACHE_KEY,
        "source": src.name,
        "source_sha256": source_sha,
        "source_bytes": src.stat().st_size,
        "output": dst.name,
        "output_sha256": sha(dst),
        "output_bytes": dst.stat().st_size,
        "size_reduction_percent": 100 * (1 - dst.stat().st_size / src.stat().st_size),
        "elapsed_s": time.time() - started,
        **info,
        "samples": results,
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
