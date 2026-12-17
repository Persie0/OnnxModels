#!/usr/bin/env python3
"""Rewrite a fixed-size waveform input in a TFLite model, with source SHA pinning."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import flatbuffers
from tensorflow.lite.python import schema_py_generated as schema


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rewrite(source: Path, destination: Path, expected_sha256: str,
            frames: int, channels: int = 2) -> dict:
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must differ")
    actual = sha256(source)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    raw = source.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(raw, 0))
    if len(model.subgraphs) != 1:
        raise ValueError("expected exactly one subgraph")
    sg = model.subgraphs[0]
    if len(sg.inputs) != 1:
        raise ValueError("expected exactly one model input")
    tensor = sg.tensors[int(sg.inputs[0])]
    if len(tensor.shape) != 2 or int(tensor.shape[1]) != channels:
        raise ValueError(f"expected [frames, {channels}] input, got {tensor.shape}")
    old_frames = int(tensor.shape[0])
    tensor.shape = [frames, channels]
    tensor.shapeSignature = [frames, channels]
    # Signature tensor maps refer to this tensor index and need no dimension edits.
    builder = flatbuffers.Builder(max(len(raw) + 1024, 1024))
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(bytes(builder.Output()))
    return {"input_sha256": actual, "output_sha256": sha256(destination),
            "input_bytes": len(raw), "output_bytes": destination.stat().st_size,
            "old_shape": [old_frames, channels], "new_shape": [frames, channels]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expected-sha256", required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--channels", type=int, default=2)
    a = p.parse_args()
    print(rewrite(a.input, a.output, a.expected_sha256, a.frames, a.channels))


if __name__ == "__main__":
    main()
