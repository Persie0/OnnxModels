#!/usr/bin/env python3
"""Create SHA-pinned Spleeter model with a shorter STFT block."""

import argparse, hashlib
from pathlib import Path
import numpy as np
import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema

SOURCE_SHA = "eecf3393deb66bea6a8860834f3cc9b22b35d55f1a5097d34d3cd17412381f2d"


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        type=Path,
        default=Path("work/v3/top25/stems_fp16_top25_int8.tflite"),
    )
    p.add_argument(
        "--output", type=Path, default=Path("work/v4/block/stems_block448.tflite")
    )
    p.add_argument("--block", type=int, choices=[384, 448], default=448)
    a = p.parse_args()
    raw = a.source.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != SOURCE_SHA:
        raise SystemExit(f"Source SHA mismatch: {sha}")
    m = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    sg = m.subgraphs[0]

    def change(i, axis, expected):
        b = m.buffers[sg.tensors[i].buffer]
        arr = np.frombuffer(b.data, dtype="<i4").copy()
        assert arr[axis] == expected
        arr[axis] = expected * a.block // 512
        b.data = arr.view(np.uint8)

    change(59, 0, 512)
    changed = sorted(
        {
            int(op.inputs[0])
            for op in sg.operators
            if max(
                m.operatorCodes[op.opcodeIndex].builtinCode,
                m.operatorCodes[op.opcodeIndex].deprecatedBuiltinCode,
            )
            == schema.BuiltinOperator.TRANSPOSE_CONV
        }
    )
    assert changed == list(range(1200, 1230))
    for i in changed:
        dims = np.frombuffer(m.buffers[sg.tensors[i].buffer].data, dtype="<i4")
        assert dims.size == 4 and dims[1] * 2 == dims[2]
        change(i, 1, int(dims[1]))
    for t in sg.tensors:
        if m.buffers[t.buffer].data is not None:
            continue
        for key in ("shape", "shapeSignature"):
            dims = getattr(t, key)
            if (
                dims is not None
                and len(dims) == 4
                and dims[1] in (8, 16, 32, 64, 128, 256, 512)
            ):
                dims = dims.copy()
                dims[1] = int(dims[1]) * a.block // 512
                setattr(t, key, dims)
    builder = flatbuffers.Builder(1024)
    root = m.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_bytes(bytes(builder.Output()))
    print(
        f"updated transpose-conv shapes {changed}; wrote {a.output}; sha256={hashlib.sha256(a.output.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
