"""Build verified graph-only patches for the Apple ONNX Runtime provider."""
import argparse
import base64
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "flutter_super_resolution/assets/coreml.json.gz"


def rewrite(model):
    graph = model.graph
    uses = Counter(i for n in graph.node for i in n.input)
    uses.update(o.name for o in graph.output)
    constants = {t.name: t for t in graph.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in graph.value_info}

    def constant(name):
        return numpy_helper.to_array(constants[name])

    nodes = []

    def emit(op, inputs, output, **attrs):
        nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
        return output

    def literal(name, value, dtype=np.int64):
        return emit("Constant", [], name,
                    value=numpy_helper.from_array(np.array(value, dtype=dtype)))

    one = literal("coreml_one", [1], np.float32)
    source = iter(graph.node)
    for index, n in enumerate(source):
        if n.op_type == "Softplus":
            tanh = next(source)
            if (tanh.op_type != "Tanh" or list(tanh.input) != list(n.output)
                    or uses[n.output[0]] != 1):
                raise ValueError("Expected private Softplus -> Tanh")
            # tanh(log(1+exp(x))) = s*(1+q)/(1+q*q), s=sigmoid(x), q=1-s.
            # No exponential overflow or subtraction of nearly equal squares.
            p = f"coreml_{index}_"
            s = emit("Sigmoid", n.input, p+"s")
            q = emit("Sub", [one, s], p+"q")
            a = emit("Add", [one, q], p+"a")
            b = emit("Mul", [s, a], p+"b")
            c = emit("Mul", [q, q], p+"c")
            d = emit("Add", [one, c], p+"d")
            emit("Div", [b, d], tanh.output[0])
        elif n.op_type == "ScatterND":
            data, indices, updates = n.input
            # Only replace an ordered, contiguous prefix of the channel axis.
            batch, width, h, w = shapes[data]
            count = shapes[updates][1]
            expected = [[[0, i] for i in range(count)]]
            if (batch != 1 or not 0 < count < width or
                    shapes[updates] != [1, count, h, w] or
                    not np.array_equal(constant(indices), expected) or
                    any(a.name != "reduction" or a.s != b"none" for a in n.attribute)):
                raise ValueError("Unexpected scatter layout")
            p = f"channels_{index}_"
            tail = emit("Slice", [data, literal(p+"start", [count]),
                                  literal(p+"end", [width]), literal(p+"axis", [1])],
                        p+"tail")
            emit("Concat", [updates, tail], n.output[0], axis=1)
        elif n.op_type == "Tile":
            repeats = constant(n.input[1]).tolist()[2]
            if (shapes[n.input[0]] != [1, 3, 1, 128, 128] or
                    constant(n.input[1]).tolist() != [1, 1, repeats, 1, 1] or repeats < 1):
                raise ValueError("Unexpected tile layout")
            if repeats == 1:
                emit("Identity", [n.input[0]], n.output[0])
            else:
                emit("Concat", [n.input[0]] * repeats, n.output[0], axis=2)
        else:
            nodes.append(n)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)


def evaluate(data, samples):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    return [session.run(None, {session.get_inputs()[0].name: x})[0] for x in samples]


def profile(data, sample, label):
    """Measure without profiling overhead, then trace one separate inference."""
    providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    if "XnnpackExecutionProvider" in ort.get_available_providers():
        providers.insert(1, "XnnpackExecutionProvider")
    start = perf_counter()
    session = ort.InferenceSession(data, providers=providers)
    init = perf_counter() - start
    feeds = {session.get_inputs()[0].name: sample}
    output = session.run(None, feeds)[0]
    start = perf_counter()
    for _ in range(5):
        session.run(None, feeds)
    ms = (perf_counter() - start) * 200
    del session
    with TemporaryDirectory() as work:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(work) / "trace")
        session = ort.InferenceSession(data, options, providers=providers)
        session.run(None, feeds)
        events = json.loads(Path(session.end_profiling()).read_text())
    kernels = Counter(e["args"]["provider"] for e in events
                      if e["cat"] == "Node" and e["args"].get("provider"))
    print(f"  {label}: init {init:.3f}s, mean {ms:.2f}ms, kernels {dict(kernels)}")
    if not kernels["CoreMLExecutionProvider"]:
        raise RuntimeError("No CoreML kernels observed")
    return output


def build(folder, benchmark=False):
    samples = [np.random.default_rng(42).random((1, 3, 128, 128), dtype=np.float32),
               np.zeros((1, 3, 128, 128), dtype=np.float32)]
    from PIL import Image
    with Image.open(ROOT / "assets/geminiicon.png") as img:
        samples.append(np.asarray(img.convert("RGB").resize((128, 128)),
                                  dtype=np.float32).transpose(2, 0, 1)[None] / 255)
    patches = {}
    seen = set()
    for entry in json.loads((ROOT / "assets/models.json").read_text()):
        name = entry["filename"]
        path = ROOT / entry["assetPath"] if entry.get("assetPath") else folder / name
        raw = path.read_bytes()
        if len(raw) != entry["byteSize"] or sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Unverified model {name}")
        if name in seen:
            continue
        seen.add(name)
        model = onnx.load_from_string(raw)
        ops = Counter(n.op_type for n in model.graph.node)
        print(name, ops["Conv"], ops["Softplus"], ops["ScatterND"], flush=True)
        if not ops["Softplus"]:
            continue
        # ONNX serializes the nodes before the initializers. Reuse the entire
        # original suffix, including weights, signatures and shape metadata.
        marker = model.graph.initializer[0].SerializeToString()
        cut = raw.index(marker)
        rewrite(model)
        candidate = model.SerializeToString()
        prefix = candidate[:candidate.index(marker)]
        if prefix + raw[cut:] != candidate:
            raise ValueError("Non-graph bytes changed")
        before = evaluate(raw, samples)
        after = evaluate(candidate, samples)
        for a, b in zip(before, after):
            error = np.abs(a - b)
            print("  max/mean", error.max(), error.mean(), flush=True)
            if (a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(error).all()
                    or error.max() > 1/255 or error.mean() > 1e-4):
                raise ValueError(f"Parity failed for {name}")
        if benchmark:
            baseline = profile(raw, samples[0], "original")
            patched = profile(candidate, samples[0], "patched")
            delta = np.abs(baseline - patched)
            if not np.isfinite(delta).all():
                raise ValueError("Nonfinite CoreML result")
            print("  CoreML max/mean", delta.max(), delta.mean())
        patches[name] = dict(source=entry["sha256"], target=sha256(candidate).hexdigest(),
                             offset=cut, prefix=base64.b64encode(prefix).decode())
    return gzip.compress(json.dumps(patches).encode(), mtime=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--benchmark", action="store_true",
                        help="Also profile CoreML on macOS, without writing the asset")
    args = parser.parse_args()
    if args.benchmark and "CoreMLExecutionProvider" not in ort.get_available_providers():
        parser.error("Benchmark requires ONNX Runtime with CoreML on macOS")
    result = build(args.folder, args.benchmark)
    if args.check or args.benchmark:
        if gzip.decompress(result) != gzip.decompress(ASSET.read_bytes()):
            raise SystemExit("Packaged graph patches are stale")
    else:
        ASSET.write_bytes(result)
