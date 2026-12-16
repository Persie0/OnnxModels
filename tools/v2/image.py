"""Build compact-weight variants of ONNX image models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

THRESHOLD = 1024
MODES = ("int8", "fp16")


def _cache_key(model: onnx.ModelProto, source_hash: str, mode: str) -> str:
    props = {prop.key: prop.value for prop in model.metadata_props if prop.key != "CACHE_KEY"}
    del model.metadata_props[:]
    for key, value in sorted(props.items()):
        prop = model.metadata_props.add()
        prop.key, prop.value = key, value
    payload = (
        b"image-compact-v1\0" + mode.encode() + b"\0" + source_hash.encode()
        + b"\0" + model.SerializeToString(deterministic=True)
    )
    key = hashlib.sha256(payload).hexdigest()[:40]
    prop = model.metadata_props.add()
    prop.key, prop.value = "CACHE_KEY", key
    return key


def _check_paths(source: Path, destination: Path) -> None:
    source = source.resolve()
    destination = destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("source and destination paths must not be equal or nested")


def _filter_axes(model: onnx.ModelProto) -> dict[str, int | None]:
    axes: dict[str, int | None] = {}
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx"):
            continue
        if node.op_type == "Conv" and len(node.input) > 1:
            name, axis = node.input[1], 0
        elif node.op_type == "Gemm" and len(node.input) > 1:
            trans_b = next((attr.i for attr in node.attribute if attr.name == "transB"), 0)
            name, axis = node.input[1], 0 if trans_b else 1
        else:
            continue
        if name in axes and axes[name] != axis:
            axes[name] = None
        else:
            axes[name] = axis
    return axes


def compact(source: Path, destination: Path, mode: str) -> dict:
    source, destination = Path(source), Path(destination)
    _check_paths(source, destination)
    if mode not in MODES:
        raise ValueError(f"unsupported mode: {mode}")
    model = onnx.load(str(source), load_external_data=True)
    if any(op.domain in ("", "ai.onnx") and op.version < 13 for op in model.opset_import):
        raise ValueError("compact variants require default-domain opset 13 or newer")

    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    consumers: dict[str, list[tuple[onnx.NodeProto, int]]] = {name: [] for name in initializers}
    exposed = {value.name for value in (*model.graph.input, *model.graph.output)}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name in consumers:
                # Keep opaque custom-op uses as blockers so their weights are not rewritten.
                consumers[name].append((node, index))

    all_names = set(initializers) | exposed | {
        node.name for node in model.graph.node if node.name
    } | {value.name for value in model.graph.value_info}
    new_nodes, new_initializers = [], []
    replaced_names = set()
    for name, axis in sorted(_filter_axes(model).items()):
        tensor = initializers.get(name)
        if axis is None or tensor is None or tensor.data_type != onnx.TensorProto.FLOAT:
            continue
        if len(tensor.dims) < 2 or np.prod(tensor.dims) < THRESHOLD or name in exposed:
            continue
        users = consumers[name]
        if not users or any(
            node.op_type not in ("Conv", "Gemm") or index != 1 for node, index in users
        ):
            continue
        suffixes = ("__compact_float", "__scale", "__zero", "__int8", "__fp16")
        generated_names = [name + suffix for suffix in suffixes]
        generated_nodes = [
            name + "__DequantizeLinear", name + "__CastFloat32"
        ]
        if any(generated in all_names for generated in generated_names + generated_nodes):
            continue

        array = numpy_helper.to_array(tensor)
        if not np.isfinite(array).all():
            continue
        axis %= array.ndim
        output_name = name + "__compact_float"

        if mode == "int8":
            reduction_axes = tuple(i for i in range(array.ndim) if i != axis)
            maximum = np.max(np.abs(array), axis=reduction_axes)
            scale = np.where(maximum == 0, 1.0, maximum / 127.0).astype(np.float32)
            broadcast_shape = [1] * array.ndim
            broadcast_shape[axis] = array.shape[axis]
            quantized = np.clip(
                np.rint(array / scale.reshape(broadcast_shape)), -127, 127
            ).astype(np.int8)
            scale_name, zero_name, quantized_name = (
                name + "__scale", name + "__zero", name + "__int8"
            )
            new_initializers.extend((
                numpy_helper.from_array(quantized, quantized_name),
                numpy_helper.from_array(scale, scale_name),
                numpy_helper.from_array(np.zeros((array.shape[axis],), dtype=np.int8), zero_name),
            ))
            new_nodes.append(helper.make_node(
                "DequantizeLinear", [quantized_name, scale_name, zero_name],
                [output_name], name=name + "__DequantizeLinear", axis=axis,
            ))
        else:
            half = array.astype(np.float16)
            if not np.isfinite(half).all():
                continue
            half_name = name + "__fp16"
            new_initializers.append(numpy_helper.from_array(half, half_name))
            new_nodes.append(helper.make_node(
                "Cast", [half_name], [output_name], name=name + "__CastFloat32",
                to=onnx.TensorProto.FLOAT,
            ))

        for node, index in users:
            node.input[index] = output_name
        replaced_names.add(name)
        all_names.update(generated_names + generated_nodes)

    retained = [tensor for name, tensor in initializers.items() if name not in replaced_names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained + new_initializers)
    original_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes + original_nodes)

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    key = _cache_key(model, source_hash, mode)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.checker.check_model(model)
    onnx.save(model, str(destination))
    return {
        "source": source.name,
        "variant": mode,
        "file": str(destination),
        "source_sha256": source_hash,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "cache_key": key,
        "size_bytes": destination.stat().st_size,
        "rewritten_filters": len(replaced_names),
        "node_count": len(model.graph.node),
        "op_counts": {
            op: sum(node.op_type == op for node in model.graph.node)
            for op in sorted({node.op_type for node in model.graph.node})
        },
    }


def build(source_dir: Path, output_dir: Path, report: Path | None = None) -> list[dict]:
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    _check_paths(source_dir, output_dir)
    if report is not None and Path(report).resolve().suffix.lower() == ".onnx":
        raise ValueError("report path must not use the .onnx extension")
    rows = []
    for source in sorted(source_dir.glob("*_t128_fp32.onnx")):
        for mode in MODES:
            rows.append(compact(source, output_dir / mode / source.name, mode))
    if not rows:
        raise ValueError(f"no *_t128_fp32.onnx files found in {source_dir}")
    if report is not None:
        report = Path(report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="directory of source ONNX models")
    parser.add_argument("--output", type=Path, required=True, help="directory for compact variants")
    parser.add_argument("--report", type=Path, help="optional JSON manifest path")
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.report), indent=2))


if __name__ == "__main__":
    main()
