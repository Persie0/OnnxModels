#!/usr/bin/env python3
"""Storage-only per-output-channel INT8 packing for selected FP16 TFLite filters."""

from __future__ import annotations
import argparse, hashlib
from pathlib import Path
import numpy as np
import flatbuffers
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema

MIN_FILTER_BYTES = 1024


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code(opcode):
    return max(int(opcode.builtinCode), int(opcode.deprecatedBuiltinCode))


def quant_params(scales, axis):
    q = schema.QuantizationParametersT()
    q.min = np.asarray([], dtype=np.float32)
    q.max = np.asarray([], dtype=np.float32)
    q.scale = np.asarray(scales, dtype=np.float32)
    q.zeroPoint = np.zeros(len(scales), dtype=np.int64)
    q.quantizedDimension = axis
    return q


def compact(
    input_path: Path, output_path: Path, expected_sha: str, min_bytes=MIN_FILTER_BYTES
):
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must differ")
    actual = sha(input_path)
    if actual.lower() != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha}, got {actual}")
    raw = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    if len(model.subgraphs) != 1:
        raise ValueError("expected one subgraph")
    sg = model.subgraphs[0]
    ops = sg.operators
    consumers = {}
    buf_tensors = {}
    for oi, op in enumerate(ops):
        for ti in op.inputs:
            if ti >= 0:
                consumers.setdefault(int(ti), []).append(oi)
    for ti, t in enumerate(sg.tensors):
        buf_tensors.setdefault(int(t.buffer), []).append(ti)
    dq = next(
        (
            i
            for i, c in enumerate(model.operatorCodes)
            if code(c) == int(schema.BuiltinOperator.DEQUANTIZE)
        ),
        None,
    )
    if dq is None:
        c = schema.OperatorCodeT()
        c.deprecatedBuiltinCode = int(schema.BuiltinOperator.DEQUANTIZE)
        c.builtinCode = int(schema.BuiltinOperator.DEQUANTIZE)
        c.version = 5
        model.operatorCodes.append(c)
        dq = len(model.operatorCodes) - 1
    plans = []
    for oi, op in enumerate(ops):
        if (
            code(model.operatorCodes[op.opcodeIndex])
            != int(schema.BuiltinOperator.DEQUANTIZE)
            or len(op.inputs) != 1
            or len(op.outputs) != 1
        ):
            continue
        wi = int(op.inputs[0])
        w = sg.tensors[wi]
        bi = int(w.buffer)
        if int(w.type) != int(schema.TensorType.FLOAT16) or bi <= 0 or len(w.shape) < 2:
            continue
        data = model.buffers[bi].data
        bs = bytes(data) if data is not None else b""
        shape = tuple(map(int, w.shape))
        if (
            len(bs) < min_bytes
            or len(bs) % 2
            or len(buf_tensors[bi]) != 1
            or consumers.get(wi) != [oi]
            or len(bs) != int(np.prod(shape)) * 2
        ):
            continue
        plans.append((oi, wi, 0, shape, bs, str(w.name or b"")))
    if not plans:
        raise ValueError("no eligible FP16 dequantize filters")
    plans.sort(key=lambda x: (-len(x[4]), x[5]))
    plans = plans[:25]
    before = packed = 0
    for oi, wi, axis, shape, bs, name in plans:
        tensor = sg.tensors[wi]
        vals = np.frombuffer(bs, dtype="<f2").astype(np.float32).reshape(shape)
        moved = np.moveaxis(vals, axis, 0).reshape(shape[axis], -1)
        maxima = np.max(np.abs(moved), axis=1)
        scales = np.where(maxima == 0, 1.0, maxima / 127.0).astype(np.float32)
        q = np.clip(np.rint(moved / scales[:, None]), -127, 127).astype(np.int8)
        q = np.moveaxis(q.reshape(shape), 0, axis)
        encoded = q.tobytes()
        before += len(bs)
        packed += len(encoded)
        model.buffers[int(tensor.buffer)].data = np.frombuffer(
            encoded, dtype=np.uint8
        ).copy()
        tensor.type = int(schema.TensorType.INT8)
        tensor.quantization = quant_params(scales, axis)
        tensor.name = (tensor.name or b"filter") + b"_int8_packed"
        dqop = ops[oi]
        model.operatorCodes[dqop.opcodeIndex].version = 5
    b = flatbuffers.Builder(max(len(raw) + 1024, 1024))
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(b.Output()))
    return {
        "input_sha256": actual,
        "output_sha256": sha(output_path),
        "input_bytes": len(raw),
        "output_bytes": output_path.stat().st_size,
        "filters": len(plans),
        "fp16_filter_bytes": before,
        "int8_filter_bytes": packed,
        "saved_filter_bytes": before - packed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--min-filter-bytes", type=int, default=MIN_FILTER_BYTES)
    a = p.parse_args()
    print(compact(a.input, a.output, a.expected_sha256, a.min_filter_bytes))


if __name__ == "__main__":
    main()
