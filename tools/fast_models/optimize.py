#!/usr/bin/env python3
"""Conservative static rewrites for Stem's pinned Spleeter TFLite model.

Fuses private TRANSPOSE_CONV -> ADD(constant bias) pairs into the optional
fourth TRANSPOSE_CONV input (builtin op version 3). Conv2D->MUL->ADD chains
are intentionally skipped because their Conv output also feeds skip branches.
Run verify.py for inference parity; this script never executes model code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from tensorflow.lite.python import schema_py_generated as schema


SOURCE_SHA256 = "a9d6a1a6b7fe5746175a73c6e7b8c488e67218e74474530ca448e0d209b73ccc"
EXPECTED_FUSIONS = 30
FLOAT32 = schema.TensorType.FLOAT32


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_array(model, tensor_index: int) -> np.ndarray | None:
    sg = model.subgraphs[0]
    if tensor_index < 0 or tensor_index >= len(sg.tensors):
        return None
    tensor = sg.tensors[tensor_index]
    if tensor.type != FLOAT32 or tensor.isVariable or tensor.buffer < 0:
        return None
    raw = model.buffers[tensor.buffer].data
    if raw is None:
        return None
    shape = tuple(int(x) for x in tensor.shape)
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    raw_view = np.frombuffer(raw, dtype=np.uint8)
    if raw_view.size != count * 4:
        return None
    return raw_view.view("<f4").reshape(shape).copy()


def op_kind(model, op) -> int:
    code = model.operatorCodes[int(op.opcodeIndex)]
    return max(int(code.deprecatedBuiltinCode), int(code.builtinCode))


def consumers(operators) -> dict[int, list[int]]:
    uses: dict[int, list[int]] = {}
    for oi, op in enumerate(operators):
        for tensor_index in op.inputs:
            tensor_index = int(tensor_index)
            if tensor_index >= 0:
                uses.setdefault(tensor_index, []).append(oi)
    return uses


def as_bias(value: np.ndarray, output_shape: np.ndarray) -> np.ndarray | None:
    channels = int(output_shape[-1]) if len(output_shape) else 0
    # TFLite TRANSPOSE_CONV's bias input contract is a rank-1 [C] vector.
    # Although ADD broadcasts reshaped variants, passing those directly as the
    # fused bias would change the operator contract.
    if channels <= 0 or value.ndim != 1 or value.shape != (channels,):
        return None
    return np.ascontiguousarray(value, dtype=np.float32)


def validate_paths(source: Path, output: Path) -> None:
    """Reject in-place writes, including paths that resolve to same file."""
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if source == output:
        raise ValueError("source and output must be different files")


def fuse_transpose_conv_bias(model) -> tuple[list[int], dict[str, int]]:
    sg = model.subgraphs[0]
    ops = sg.operators
    uses = consumers(ops)
    graph_inputs = {int(x) for x in sg.inputs}
    graph_outputs = {int(x) for x in sg.outputs}
    remove: set[int] = set()
    folded = 0
    rejected = Counter()

    for ti, transpose_conv in enumerate(ops):
        if op_kind(model, transpose_conv) != schema.BuiltinOperator.TRANSPOSE_CONV:
            continue
        if len(transpose_conv.inputs) != 3 or len(transpose_conv.outputs) != 1:
            rejected["unexpected_transpose_conv_arity"] += 1
            continue
        out_tensor = int(transpose_conv.outputs[0])
        if out_tensor in graph_inputs or out_tensor in graph_outputs:
            rejected["public_or_input_intermediate"] += 1
            continue
        out_users = uses.get(out_tensor, [])
        if len(out_users) != 1:
            rejected["shared_intermediate"] += 1
            continue
        add_index = out_users[0]
        add = ops[add_index]
        if op_kind(model, add) != schema.BuiltinOperator.ADD or len(add.inputs) != 2 or len(add.outputs) != 1:
            rejected["not_add_consumer"] += 1
            continue
        options = add.builtinOptions
        if options is None or int(options.fusedActivationFunction) != schema.ActivationFunctionType.NONE:
            rejected["add_has_activation"] += 1
            continue
        transpose_options = transpose_conv.builtinOptions
        if transpose_options is None or int(transpose_options.fusedActivationFunction) != schema.ActivationFunctionType.NONE:
            rejected["transpose_conv_has_activation"] += 1
            continue
        constants = [int(x) for x in add.inputs if int(x) != out_tensor]
        if len(constants) != 1:
            rejected["not_one_bias_constant"] += 1
            continue
        bias_tensor = constants[0]
        if bias_tensor in graph_inputs or bias_tensor in graph_outputs or len(uses.get(bias_tensor, [])) != 1:
            rejected["shared_bias"] += 1
            continue
        bias_values = tensor_array(model, bias_tensor)
        output_shape = sg.tensors[out_tensor].shape
        if bias_values is None:
            rejected["non_float32_or_nonconstant_bias"] += 1
            continue
        bias = as_bias(bias_values, output_shape)
        if bias is None:
            rejected["bias_shape_mismatch"] += 1
            continue
        # TFLite TRANSPOSE_CONV v3 adds the optional bias input. The original
        # op has 3 inputs; the exact same output tensor remains the public node.
        transpose_conv.inputs = np.asarray(list(transpose_conv.inputs) + [bias_tensor], dtype=np.int32)
        transpose_conv.outputs = np.asarray([int(add.outputs[0])], dtype=np.int32)
        code = model.operatorCodes[int(transpose_conv.opcodeIndex)]
        code.version = max(int(code.version), 3)
        remove.add(add_index)
        folded += 1

    sg.operators = [op for i, op in enumerate(ops) if i not in remove]
    return sorted(remove), {"transpose_conv_bias_folded": folded, **{f"skipped_{k}": v for k, v in sorted(rejected.items())}}


def serialize(model) -> bytes:
    import flatbuffers

    builder = flatbuffers.Builder(1024)
    root = model.Pack(builder)
    builder.Finish(root, file_identifier=b"TFL3")
    return bytes(builder.Output())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        validate_paths(args.source, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    source_sha = sha256(args.source)
    if source_sha != SOURCE_SHA256:
        raise SystemExit(f"wrong source model SHA256: {source_sha}; expected {SOURCE_SHA256}")
    root = schema.Model.GetRootAsModel(args.source.read_bytes(), 0)
    model = schema.ModelT.InitFromObj(root)
    if len(model.subgraphs) != 1:
        raise SystemExit("expected one subgraph")
    output_indices = [int(x) for x in model.subgraphs[0].outputs]
    before = Counter(op_kind(model, op) for op in model.subgraphs[0].operators)
    removed, changes = fuse_transpose_conv_bias(model)
    if changes.get("transpose_conv_bias_folded") != EXPECTED_FUSIONS:
        raise SystemExit(f"expected {EXPECTED_FUSIONS} safe fusions, got {changes}")
    if [int(x) for x in model.subgraphs[0].outputs] != output_indices:
        raise SystemExit("public output tensor indices changed")
    after = Counter(op_kind(model, op) for op in model.subgraphs[0].operators)
    payload = serialize(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix=f".{args.output.name}.", suffix=".tmp", delete=False) as staged:
        staged.write(payload)
        staged_path = Path(staged.name)
    os.replace(staged_path, args.output)
    print(json.dumps({
        "source": str(args.source),
        "source_sha256": source_sha,
        "candidate": str(args.output),
        "candidate_sha256": hashlib.sha256(payload).hexdigest(),
        "source_size_bytes": args.source.stat().st_size,
        "candidate_size_bytes": len(payload),
        "operators_before": int(sum(before.values())),
        "operators_after": int(sum(after.values())),
        "removed_add_operator_indices": removed,
        "changes": changes,
        "outputs": output_indices,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
