#!/usr/bin/env python3
"""Pack large TFLite Conv2D filters as FP16 constants with FP32 dequantization.

This changes storage only: convolution inputs, accumulators, activations, graph
IO, and all DSP remain FP32. Every converted filter is followed by a builtin
DEQUANTIZE op. The required SHA pin prevents accidentally packing a model other
than the reviewed/fused reference artifact.

Requires TensorFlow 2.16.1's generated TFLite schema module and NumPy.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import flatbuffers
import tensorflow as tf  # Import first so TF exposes its generated schema module.
from tensorflow.lite.python import schema_py_generated as schema


MIN_FILTER_BYTES = 1 << 20
REFERENCE_BASELINE_OP_COUNT = 911


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def builtin_code(opcode):
    # Older TFLite models encode the enum in deprecatedBuiltinCode while newer
    # models use builtinCode. Taking max is the convention in TFLite readers.
    return max(int(opcode.builtinCode), int(opcode.deprecatedBuiltinCode))


def pack_fp16(input_path: Path, output_path: Path, expected_sha: str,
              min_filter_bytes: int = MIN_FILTER_BYTES) -> dict:
    actual_sha = sha256(input_path)
    if actual_sha.lower() != expected_sha.lower():
        raise ValueError(
            f"SHA-256 mismatch for {input_path}: expected {expected_sha}, got {actual_sha}"
        )

    original = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(original, 0))
    if len(model.subgraphs) != 1:
        raise ValueError(f"Expected one subgraph, found {len(model.subgraphs)}")
    subgraph = model.subgraphs[0]
    input_operator_count = len(subgraph.operators)
    if input_operator_count >= REFERENCE_BASELINE_OP_COUNT:
        raise ValueError(
            "Input does not appear to be the fusion-produced reference model: "
            f"operator count is {input_operator_count} (expected < "
            f"{REFERENCE_BASELINE_OP_COUNT})"
        )

    conv_codes = {
        int(schema.BuiltinOperator.CONV_2D),
        int(schema.BuiltinOperator.TRANSPOSE_CONV),
    }
    tensor_consumers: dict[int, list[int]] = {}
    buffer_tensors: dict[int, list[int]] = {}
    for op_index, op in enumerate(subgraph.operators):
        for tensor_index in op.inputs:
            if tensor_index >= 0:
                tensor_consumers.setdefault(int(tensor_index), []).append(op_index)
    for tensor_index, tensor in enumerate(subgraph.tensors):
        buffer_tensors.setdefault(int(tensor.buffer), []).append(tensor_index)

    dequant_code = next(
        (i for i, code in enumerate(model.operatorCodes)
         if builtin_code(code) == int(schema.BuiltinOperator.DEQUANTIZE)),
        None,
    )
    if dequant_code is None:
        code = schema.OperatorCodeT()
        code.deprecatedBuiltinCode = int(schema.BuiltinOperator.DEQUANTIZE)
        code.builtinCode = int(schema.BuiltinOperator.DEQUANTIZE)
        code.version = 1
        model.operatorCodes.append(code)
        dequant_code = len(model.operatorCodes) - 1

    plans: list[tuple[int, int, int]] = []
    for op_index, op in enumerate(subgraph.operators):
        code = builtin_code(model.operatorCodes[op.opcodeIndex])
        if code not in conv_codes:
            continue
        if len(op.inputs) < 2:
            continue
        weight_index = int(op.inputs[1])
        if weight_index < 0:
            continue
        weight = subgraph.tensors[weight_index]
        if int(weight.type) != int(schema.TensorType.FLOAT32):
            continue
        if int(weight.buffer) <= 0 or len(weight.shape) == 0:
            continue
        raw = model.buffers[weight.buffer].data
        raw_bytes = bytes(raw) if raw is not None else b""
        if len(raw_bytes) < min_filter_bytes or len(raw_bytes) % 4:
            continue
        if len(buffer_tensors.get(int(weight.buffer), [])) != 1:
            continue
        if tensor_consumers.get(weight_index, []) != [op_index]:
            continue
        expected_count = int(np.prod(weight.shape, dtype=np.int64))
        if len(raw_bytes) != expected_count * 4:
            continue
        plans.append((op_index, weight_index, len(raw_bytes)))

    if not plans:
        raise ValueError("No eligible large, uniquely-used FP32 convolution filters found")

    inserted_by_op: dict[int, list] = {}
    original_bytes = 0
    packed_bytes = 0
    for op_index, weight_index, raw_size in plans:
        op = subgraph.operators[op_index]
        weight = subgraph.tensors[weight_index]
        f32 = np.frombuffer(bytes(model.buffers[weight.buffer].data), dtype="<f4")
        f16_values = f32.astype("<f2")
        if not np.isfinite(f16_values).all():
            raise ValueError(f"FP16 conversion produced non-finite filter values: tensor {weight_index}")
        f16_data = f16_values.tobytes()

        # A NumPy byte vector lets FlatBuffers emit the large payload through
        # its bulk-vector path instead of appending ~94M Python integers.
        model.buffers[weight.buffer].data = np.frombuffer(f16_data, dtype=np.uint8).copy()
        weight.type = int(schema.TensorType.FLOAT16)
        old_name = weight.name or b"filter"
        weight.name = old_name + b"_fp16_packed"

        packed_tensor_index = weight_index
        dequant_output = schema.TensorT()
        dequant_output.shape = np.asarray(weight.shape, dtype=np.int32)
        dequant_output.type = int(schema.TensorType.FLOAT32)
        dequant_output.buffer = 0
        dequant_output.name = old_name + b"_fp32_dequantized"
        dequant_output.isVariable = False
        dequant_tensor_index = len(subgraph.tensors)
        subgraph.tensors.append(dequant_output)

        dequant = schema.OperatorT()
        dequant.opcodeIndex = dequant_code
        dequant.inputs = np.asarray([packed_tensor_index], dtype=np.int32)
        dequant.outputs = np.asarray([dequant_tensor_index], dtype=np.int32)
        dequant.builtinOptionsType = int(schema.BuiltinOptions.NONE)
        dequant.builtinOptions = None
        dequant.customOptions = None
        dequant.customOptionsFormat = int(schema.CustomOptionsFormat.FLEXBUFFERS)
        inserted_by_op.setdefault(op_index, []).append(dequant)
        op.inputs = np.array(op.inputs, dtype=np.int32, copy=True)
        op.inputs[1] = dequant_tensor_index
        original_bytes += raw_size
        packed_bytes += len(f16_data)

    # Insert each dequant immediately before the op consuming its result.
    rewritten = []
    for i, op in enumerate(subgraph.operators):
        rewritten.extend(inserted_by_op.get(i, []))
        rewritten.append(op)
    subgraph.operators = rewritten

    builder = flatbuffers.Builder(max(len(original) + 1024, 1024))
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    packed_model = bytes(builder.Output())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(packed_model)

    return {
        "input": str(input_path),
        "input_sha256": actual_sha,
        "output": str(output_path),
        "output_sha256": hashlib.sha256(packed_model).hexdigest(),
        "input_bytes": len(original),
        "output_bytes": len(packed_model),
        "eligible_filters": len(plans),
        "fp32_filter_bytes": original_bytes,
        "fp16_filter_bytes": packed_bytes,
        "saved_filter_bytes": original_bytes - packed_bytes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-sha256", required=True,
        help="Required pin of the reviewed fused FP32 input model SHA-256.",
    )
    parser.add_argument("--min-filter-bytes", type=int, default=MIN_FILTER_BYTES)
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Input and output paths must differ")
        result = pack_fp16(args.input, args.output, args.expected_sha256, args.min_filter_bytes)
    except Exception as exc:
        print(f"pack_fp16: {exc}", file=sys.stderr)
        return 2
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
