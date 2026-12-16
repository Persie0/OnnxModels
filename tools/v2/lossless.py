#!/usr/bin/env python3
"""Losslessly compact repeated Anime4xHigh ONNX constants."""

import argparse
import hashlib
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCE_SHA256 = "230f68f549ff19fed6f04ff1af9cc225888d4bf87293c33bb1b3466514bdcf4c"
TABLE_SHAPE = (1, 6, 256, 64)
MASK_SHAPE = (1, 64, 1, 256, 64)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def first_unique(values):
    flat = values.reshape(-1)
    _, first, inverse = np.unique(
        flat.view(np.uint32), return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    remap = np.empty(len(order), dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    return flat[first[order]].copy(), remap[inverse].reshape(values.shape)


def transform(src, dst):
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("input and output paths must differ")
    if sha(src) != SOURCE_SHA256:
        raise ValueError("input SHA-256 does not match the supported source model")
    model = onnx.load(src)
    graph = model.graph
    inits = list(graph.initializer)
    replacements, generated, nodes, remove = {}, [], [], set()
    shared_maps = {}
    for init in inits:
        arr = numpy_helper.to_array(init)
        if arr.dtype != np.float32:
            continue
        if arr.shape == TABLE_SHAPE:
            vals, idx = first_unique(arr)
            if len(vals) > np.iinfo(np.int16).max:
                raise ValueError(f"table dictionary too large: {init.name}")
            vname = init.name + "__values"
            generated.append(numpy_helper.from_array(vals, vname))
            key = idx.astype(np.int16).tobytes()
            if key not in shared_maps:
                iname = init.name + "__map16"
                generated.append(numpy_helper.from_array(idx.astype(np.int16), iname))
                shared_maps[key] = (iname, idx.shape)
            iname, shape = shared_maps[key]
            ixname = init.name + "__map32"
            nodes.append(
                helper.make_node(
                    "Cast",
                    [iname],
                    [ixname],
                    to=onnx.TensorProto.INT32,
                    name=ixname + "_cast",
                )
            )
            nodes.append(
                helper.make_node(
                    "Gather",
                    [vname, ixname],
                    [init.name],
                    axis=0,
                    name=init.name + "_expand",
                )
            )
            remove.add(init.name)
            replacements[init.name] = (vals, idx)
        elif arr.shape == MASK_SHAPE and np.unique(arr).size == 2:
            # Rows are 64-wide vectors; one repeated row dictionary and uint8 map.
            rows = arr.reshape(-1, 64)
            bits = rows.view(np.uint32).reshape(rows.shape)
            uniq, first, inv = np.unique(
                bits, axis=0, return_index=True, return_inverse=True
            )
            order = np.argsort(first)
            if len(order) > 256:
                raise ValueError(f"mask needs more than 256 unique rows: {init.name}")
            remap = np.empty(len(order), dtype=np.uint8)
            remap[order] = np.arange(len(order), dtype=np.uint8)
            rowvals = rows[first[order]].copy()
            mapname, rowsname, ixname = (
                init.name + suffix for suffix in ("__rows8", "__rows", "__rows32")
            )
            generated.extend(
                [
                    numpy_helper.from_array(rowvals, rowsname),
                    numpy_helper.from_array(remap[inv].reshape(rows.shape[0]), mapname),
                ]
            )
            nodes.append(
                helper.make_node(
                    "Cast",
                    [mapname],
                    [ixname],
                    to=onnx.TensorProto.INT32,
                    name=ixname + "_cast",
                )
            )
            gathername = init.name + "__gather_rows"
            nodes.append(
                helper.make_node(
                    "Gather", [rowsname, ixname], [gathername], axis=0, name=gathername
                )
            )
            shape_name = init.name + "__shape"
            generated.append(
                numpy_helper.from_array(
                    np.asarray(MASK_SHAPE, dtype=np.int64), shape_name
                )
            )
            nodes.append(
                helper.make_node(
                    "Reshape",
                    [gathername, shape_name],
                    [init.name],
                    name=init.name + "__reshape",
                )
            )
            remove.add(init.name)
            replacements[init.name] = (rowvals, remap[inv].reshape(-1))
        elif arr.shape == MASK_SHAPE and np.all(arr == 0):
            sname = init.name + "__shape"
            generated.append(
                numpy_helper.from_array(np.asarray(MASK_SHAPE, dtype=np.int64), sname)
            )
            nodes.append(
                helper.make_node(
                    "ConstantOfShape",
                    [sname],
                    [init.name],
                    name=init.name + "__zero",
                    value=numpy_helper.from_array(np.array([0], np.float32)),
                )
            )
            remove.add(init.name)
            replacements[init.name] = (np.array([0], np.float32), None)
    kept = [x for x in inits if x.name not in remove]
    del graph.initializer[:]
    graph.initializer.extend(kept + generated)
    oldnodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes + oldnodes)
    del graph.value_info[:]
    for prop in model.metadata_props:
        if prop.key == "CACHE_KEY":
            prop.value = hashlib.sha256(
                (SOURCE_SHA256 + ":anime4xhigh-lossless-v2").encode()
            ).hexdigest()[:32]
    if len(replacements) != 26:
        raise ValueError(f"expected 26 changed tensors, found {len(replacements)}")
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, dst)
    return len(replacements)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    a = p.parse_args()
    n = transform(a.input, a.output)
    print(f"compressed {n} constants; output_sha256={sha(a.output)}")


if __name__ == "__main__":
    main()
