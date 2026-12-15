#!/usr/bin/env python3
"""Specialize the reviewed Spleeter FP32 model for one fixed 8 s input.

This is deliberately not a general model optimizer. It accepts one SHA-pinned
source artifact, validates the one-subgraph/five-output contract and the
observed TRANSPOSE_CONV output shapes, replaces their dynamic shape operands
with int32 constants, then prunes only dead SHAPE/STRIDED_SLICE/MUL/PACK ops.
The resulting model is fixed to [352800, 2] float32 input at 44.1 kHz. It must
not be used for other lengths/rates/layouts.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import flatbuffers
import numpy as np

PINNED_SHA256 = "94572d84aa9b88bcf8fdde119d5c063b3fd4cf5d94487e04a0d647b41cd3bf8c"
FIXED_INPUT_SHAPE = (352800, 2)
EXPECTED_TRANSPOSE_CONV_COUNT = 30
PRUNABLE = {"SHAPE", "STRIDED_SLICE", "MUL", "PACK"}


def load_schema():
    from tensorflow.lite.python import schema_py_generated
    return schema_py_generated


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_input_shape(shape: tuple[int, ...] | list[int]) -> None:
    if tuple(int(x) for x in shape) != FIXED_INPUT_SHAPE:
        raise ValueError(f"input shape must be exactly {FIXED_INPUT_SHAPE}; got {tuple(shape)}")


def validate_model_sha(actual: str, expected: str = PINNED_SHA256) -> None:
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch: expected {expected}, got {actual}")


def builtin_names(schema, model) -> dict[int, str]:
    reverse = {
        value: name for name, value in vars(schema.BuiltinOperator).items()
        if isinstance(value, int)
    }
    codes = {}
    for index, code in enumerate(model.operatorCodes):
        value = max(int(code.builtinCode), int(code.deprecatedBuiltinCode))
        codes[index] = reverse.get(value, str(value))
    return codes


def observe_transpose_shapes(model_path: Path) -> list[tuple[int, ...]]:
    """Use a real fixed-input Flex/TFLite invocation to capture output metadata."""
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=1)
    detail = interpreter.get_input_details()[0]
    if detail["dtype"] != np.float32 or tuple(detail["shape_signature"]) != (-1, 2):
        raise ValueError(f"Unsupported model input signature: {detail}")
    interpreter.resize_tensor_input(detail["index"], FIXED_INPUT_SHAPE, strict=False)
    interpreter.allocate_tensors()
    interpreter.set_tensor(detail["index"], np.zeros(FIXED_INPUT_SHAPE, dtype=np.float32))
    interpreter.invoke()
    tensor_details = {int(d["index"]): d for d in interpreter.get_tensor_details()}
    ops = [op for op in interpreter._get_ops_details() if op["op_name"] == "TRANSPOSE_CONV"]
    if len(ops) != EXPECTED_TRANSPOSE_CONV_COUNT:
        raise ValueError(f"Expected {EXPECTED_TRANSPOSE_CONV_COUNT} runtime TRANSPOSE_CONV ops, got {len(ops)}")
    shapes: list[tuple[int, ...]] = []
    for op in ops:
        out_index = int(op["outputs"][0])
        detail = tensor_details[out_index]
        shape = tuple(int(x) for x in detail["shape"])
        if len(shape) != 4 or any(dim <= 0 for dim in shape):
            raise ValueError(f"Invalid runtime TRANSPOSE_CONV output shape: {shape}")
        shapes.append(shape)
    del interpreter
    return shapes


def specialize(input_path: Path, output_path: Path, expected_sha: str = PINNED_SHA256) -> dict[str, Any]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must differ")
    digest = sha256(input_path)
    validate_model_sha(digest, expected_sha)
    schema = load_schema()
    source = input_path.read_bytes()
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(source, 0))
    if len(model.subgraphs) != 1:
        raise ValueError(f"Expected exactly one subgraph, got {len(model.subgraphs)}")
    if len(model.buffers) < 1:
        raise ValueError("Missing model buffers")
    subgraph = model.subgraphs[0]
    if len(subgraph.inputs) != 1 or len(subgraph.outputs) != 5:
        raise ValueError("Expected one fixed input and exactly five outputs")
    input_tensor = subgraph.tensors[int(subgraph.inputs[0])]
    if tuple(int(x) for x in input_tensor.shapeSignature) != (-1, 2):
        raise ValueError(f"Expected dynamic [-1,2] source signature; got {input_tensor.shapeSignature}")
    validate_input_shape(FIXED_INPUT_SHAPE)
    if int(input_tensor.type) != int(schema.TensorType.FLOAT32):
        raise ValueError("Expected float32 model input")
    input_tensor.shape = np.asarray(FIXED_INPUT_SHAPE, dtype=np.int32)
    input_tensor.shapeSignature = np.asarray(FIXED_INPUT_SHAPE, dtype=np.int32)

    codes = builtin_names(schema, model)
    transpose_ops = [op for op in subgraph.operators if codes[op.opcodeIndex] == "TRANSPOSE_CONV"]
    if len(transpose_ops) != EXPECTED_TRANSPOSE_CONV_COUNT:
        raise ValueError(f"Expected {EXPECTED_TRANSPOSE_CONV_COUNT} TRANSPOSE_CONV ops, got {len(transpose_ops)}")

    observed_shapes = observe_transpose_shapes(input_path)
    replaced = 0
    original_tensor_count = len(subgraph.tensors)
    for op, observed_shape in zip(transpose_ops, observed_shapes):
        if len(op.inputs) < 3:
            raise ValueError("Malformed TRANSPOSE_CONV operator")
        shape_index = int(op.inputs[0])
        if shape_index < 0 or shape_index >= len(subgraph.tensors):
            raise ValueError("Invalid TRANSPOSE_CONV shape tensor index")
        tensor = subgraph.tensors[shape_index]
        if int(tensor.type) != int(schema.TensorType.INT32) or tuple(tensor.shape) != (4,):
            raise ValueError(f"Unexpected TRANSPOSE_CONV shape tensor type/shape at tensor {shape_index}")
        # Point at a fresh constant tensor; preserve the old producer until dead-op pruning.
        const_buffer = schema.BufferT()
        const_buffer.data = np.frombuffer(
            np.asarray(observed_shape, dtype="<i4").tobytes(), dtype=np.uint8
        ).copy()
        const_buffer_index = len(model.buffers)
        model.buffers.append(const_buffer)
        const_tensor = schema.TensorT()
        const_tensor.shape = np.asarray([4], dtype=np.int32)
        const_tensor.type = int(schema.TensorType.INT32)
        const_tensor.buffer = const_buffer_index
        const_tensor.name = (tensor.name or b"transpose_conv_shape") + b"_fixed_8s"
        const_tensor.isVariable = False
        new_index = len(subgraph.tensors)
        subgraph.tensors.append(const_tensor)
        op.inputs = np.asarray(op.inputs, dtype=np.int32).copy()
        op.inputs[0] = new_index
        replaced += 1

    # Iteratively remove only now-dead, whitelisted shape-building operations.
    pruned = 0
    graph_outputs = {int(x) for x in subgraph.outputs}
    while True:
        consumers: dict[int, int] = {}
        for op in subgraph.operators:
            for idx in op.inputs:
                if int(idx) >= 0:
                    consumers[int(idx)] = consumers.get(int(idx), 0) + 1
        kept = []
        removed = 0
        for op in subgraph.operators:
            name = codes[op.opcodeIndex]
            outputs = [int(x) for x in op.outputs]
            if name in PRUNABLE and outputs and all(x not in graph_outputs and consumers.get(x, 0) == 0 for x in outputs):
                removed += 1
            else:
                kept.append(op)
        if not removed:
            break
        subgraph.operators = kept
        pruned += removed

    builder = flatbuffers.Builder(max(len(source) + 1_000_000, 1024))
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    result = bytes(builder.Output())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(result)
    return {
        "input": str(input_path), "input_sha256": digest,
        "output": str(output_path), "output_sha256": hashlib.sha256(result).hexdigest(),
        "fixed_input_shape": list(FIXED_INPUT_SHAPE),
        "transpose_conv_shape_operands_specialized": replaced,
        "observed_transpose_conv_output_shapes": [list(s) for s in observed_shapes],
        "added_constant_tensors": len(subgraph.tensors) - original_tensor_count,
        "pruned_dead_shape_ops": pruned,
        "operators_before": len(model.subgraphs[0].operators) + pruned,
        "operators_after": len(model.subgraphs[0].operators),
        "input_bytes": len(source), "output_bytes": len(result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input model not found: {args.input}")
    print(__import__("json").dumps(specialize(args.input, args.output), indent=2))


if __name__ == "__main__":
    main()
