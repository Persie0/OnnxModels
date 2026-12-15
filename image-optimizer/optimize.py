"""Conservative, reusable ONNX graph preparation for mobile SR models.

Only applies graph rewrites that preserve the represented function. The caller
remains responsible for checking numerical parity against the source model.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


OPTIMIZER_VERSION = "fast-models-optimizer-v1"


def _attrs(node: onnx.NodeProto) -> dict[str, Any]:
    result = {}
    for attribute in node.attribute:
        value = onnx.helper.get_attribute_value(attribute)
        result[attribute.name] = value.decode("utf-8") if isinstance(value, bytes) else value
    return result


def _const_array(name: str, initializers: dict[str, onnx.TensorProto]) -> np.ndarray | None:
    tensor = initializers.get(name)
    if tensor is None or tensor.data_location == onnx.TensorProto.EXTERNAL:
        return None
    try:
        return numpy_helper.to_array(tensor)
    except Exception:
        return None


def _safe_resize_identity(node: onnx.NodeProto, initializers: dict[str, onnx.TensorProto], graph_inputs: set[str]) -> bool:
    # ONNX Resize inputs are X, roi, scales, sizes (then optional axes).
    # Require constant unit scales, no explicit sizes/axes, and default ROI.
    if len(node.input) < 3 or not node.input[2] or (len(node.input) > 1 and node.input[1]) or (len(node.input) > 3 and node.input[3]) or (len(node.input) > 4 and node.input[4]):
        return False
    scales = _const_array(node.input[2], initializers)
    if scales is None or scales.size == 0 or not np.all(scales == 1):
        return False
    # Narrow proof: default ROI, no explicit axes/sizes, nearest interpolation.
    attrs = _attrs(node)
    # A graph input may override an initializer at runtime; its stored default
    # does not prove that the executed scales are unit values.
    if node.input[2] in graph_inputs:
        return False
    # Older Resize schemas express axes as an attribute. Leave those to the
    # runtime optimizer rather than making assumptions about schema versions.
    if "axes" in attrs:
        return False
    if attrs.get("mode", "nearest") != "nearest" or attrs.get("coordinate_transformation_mode", "half_pixel") not in ("asymmetric", "half_pixel"):
        return False
    if attrs.get("nearest_mode", "round_prefer_floor") not in ("floor", "round_prefer_floor"):
        return False
    return True


def _rewrite_pixel_shuffle(model: onnx.ModelProto) -> dict[str, int]:
    graph = model.graph
    initializers = {item.name: item for item in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output if output}
    uses = Counter(name for node in graph.node for name in node.input if name)
    graph_outputs = {output.name for output in graph.output}
    graph_inputs = {item.name for item in graph.input}
    removed: set[int] = set()
    renames: dict[str, str] = {}
    counts = {"depth_to_space_crd_to_dcr": 0, "depth_to_space_identity_removed": 0, "resize_identity_removed": 0}

    for node in list(graph.node):
        if node.domain not in ("", "ai.onnx"):
            continue
        if node.op_type == "DepthToSpace" and len(node.input) == 1 and len(node.output) == 1:
            attrs = _attrs(node)
            block = int(attrs.get("blocksize", 0))
            if block == 1:
                renames[node.output[0]] = node.input[0]
                removed.add(id(node))
                counts["depth_to_space_identity_removed"] += 1
                continue
            if block < 2 or attrs.get("mode", "DCR") != "CRD":
                continue
            conv = producers.get(node.input[0])
            if conv is None or conv.domain not in ("", "ai.onnx") or conv.op_type != "Conv" or len(conv.input) not in (2, 3) or not conv.input[1]:
                continue
            # Private means the Conv output has no other consumers or graph
            # outputs, and its weights/bias are private constant initializers.
            if uses[conv.output[0]] != 1 or conv.output[0] in graph_outputs:
                continue
            if uses[conv.input[1]] != 1 or conv.input[1] not in initializers:
                continue
            if conv.input[1] in graph_outputs:
                continue
            if conv.input[1] in graph_inputs:
                continue
            if len(conv.input) == 3 and (not conv.input[2] or uses[conv.input[2]] != 1 or conv.input[2] not in initializers):
                continue
            if len(conv.input) == 3 and conv.input[2] in graph_inputs:
                continue
            if len(conv.input) == 3 and conv.input[2] in graph_outputs:
                continue
            if int(_attrs(conv).get("group", 1)) != 1:
                continue
            weights = _const_array(conv.input[1], initializers)
            if weights is None or weights.ndim < 1 or weights.shape[0] % (block * block):
                continue
            out_channels = weights.shape[0] // (block * block)
            if out_channels < 1:
                continue
            permutation = np.asarray([c * block * block + p for p in range(block * block) for c in range(out_channels)], dtype=np.int64)
            reordered = np.ascontiguousarray(weights[permutation])
            old_weight = initializers[conv.input[1]]
            new_weight = numpy_helper.from_array(reordered, conv.input[1])
            new_weight.doc_string = old_weight.doc_string
            old_weight.CopyFrom(new_weight)
            if len(conv.input) == 3:
                bias = _const_array(conv.input[2], initializers)
                if bias is None or bias.ndim != 1 or bias.size != weights.shape[0]:
                    # Weights were modified above; restore from backup on this
                    # malformed graph and leave it alone.
                    initializers[conv.input[1]].CopyFrom(numpy_helper.from_array(weights, conv.input[1]))
                    continue
                old_bias = initializers[conv.input[2]]
                new_bias = numpy_helper.from_array(np.ascontiguousarray(bias[permutation]), conv.input[2])
                new_bias.doc_string = old_bias.doc_string
                old_bias.CopyFrom(new_bias)
            for attr in node.attribute:
                if attr.name == "mode":
                    attr.s = b"DCR"
                    break
            else:
                attr = node.attribute.add()
                attr.name = "mode"
                attr.type = onnx.AttributeProto.STRING
                attr.s = b"DCR"
            counts["depth_to_space_crd_to_dcr"] += 1

        elif node.domain in ("", "ai.onnx") and node.op_type == "Resize" and len(node.input) >= 1 and len(node.output) == 1 and _safe_resize_identity(node, initializers, graph_inputs):
            renames[node.output[0]] = node.input[0]
            removed.add(id(node))
            counts["resize_identity_removed"] += 1

    if renames:
        def resolve(name: str) -> str:
            seen: set[str] = set()
            while name in renames and name not in seen:
                seen.add(name)
                name = renames[name]
            return name

        kept = [node for node in graph.node if id(node) not in removed]
        del graph.node[:]
        graph.node.extend(kept)
        for node in graph.node:
            for index, name in enumerate(node.input):
                if name in renames:
                    node.input[index] = resolve(name)
        for output in graph.output:
            if output.name in renames:
                replacement = resolve(output.name)
                # Graph output names are part of the model API; preserve them.
                graph.node.append(helper.make_node("Identity", [replacement], [output.name]))
    return counts


def _basic_fold(source: Path, destination: Path) -> None:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.optimized_model_filepath = str(destination)
    # Session construction runs ORT's portable basic passes and saves result.
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])


def _set_cache_metadata(model: onnx.ModelProto, source_hash: str, rewrites: dict[str, int]) -> str:
    # Hash a canonical model without CACHE_KEY to avoid self-reference. The
    # source hash ensures distinct source artifacts never share compilation cache.
    props = {item.key: item.value for item in model.metadata_props if item.key != "CACHE_KEY"}
    del model.metadata_props[:]
    for key in sorted(props):
        item = model.metadata_props.add()
        item.key, item.value = key, props[key]
    model_bytes = model.SerializeToString(deterministic=True)
    payload = OPTIMIZER_VERSION.encode() + b"\0" + source_hash.encode() + b"\0" + model_bytes
    for key in sorted(rewrites):
        payload += f"\0{key}={rewrites[key]}".encode()
    cache_key = hashlib.sha256(payload).hexdigest()[:40]
    item = model.metadata_props.add()
    item.key, item.value = "CACHE_KEY", cache_key
    return cache_key


def optimize(source: Path, destination: Path) -> dict[str, Any]:
    """Optimize one ONNX model and atomically write destination.

    Returns structured change counts and SHA/cache information. Raises on
    malformed/unsupported input rather than replacing the destination.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("source and destination must be different paths")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fast-models-") as temp_dir:
        folded_path = Path(temp_dir) / "folded.onnx"
        _basic_fold(source, folded_path)
        model = onnx.load(str(folded_path), load_external_data=True)
        original = onnx.load(str(source), load_external_data=True)
        # Preserve source metadata (ORT's optimized save can drop custom props).
        old_props = {item.key: item.value for item in original.metadata_props}
        new_props = {item.key: item.value for item in model.metadata_props}
        merged = {**old_props, **new_props}
        del model.metadata_props[:]
        for key in sorted(merged):
            item = model.metadata_props.add()
            item.key, item.value = key, merged[key]
        # ORT may add contrib-domain opsets. Keep only imports actually used.
        used_domains = {node.domain for node in model.graph.node}
        imports = [entry for entry in model.opset_import if entry.domain in used_domains or entry.domain in ("", "ai.onnx")]
        del model.opset_import[:]
        model.opset_import.extend(imports)
        rewrites = _rewrite_pixel_shuffle(model)
        onnx.checker.check_model(model)
        cache_key = _set_cache_metadata(model, source_hash, rewrites)
        # Save next to temp, then replace atomically; external tensors are embedded.
        with tempfile.TemporaryDirectory(prefix="fast-models-stage-", dir=destination.parent) as stage_dir:
            staged = Path(stage_dir) / "optimized.onnx"
            onnx.save_model(model, str(staged))
            onnx.checker.check_model(str(staged))
            os.replace(staged, destination)
        return {
            "source_sha256": source_hash,
            "destination_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "cache_key": cache_key,
            "optimizer_version": OPTIMIZER_VERSION,
            "changes": {
                "ort_basic_optimization": True,
                **rewrites,
            },
        }
