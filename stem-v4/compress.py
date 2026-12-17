import argparse, hashlib, base64, zlib
from pathlib import Path
import numpy as np
import flatbuffers
from tensorflow.lite.python import schema_py_generated as s


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--input", type=Path, default=Path("work/v4/block/stems_block448.tflite")
    )
    p.add_argument(
        "--output", type=Path, default=Path("work/v4/aware/5stems_v4.tflite")
    )
    p.add_argument("--rank", type=int, default=320)
    a = p.parse_args()
    raw = a.input.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "8e92c451c879fc4da8dc561ccaaa4708026a056f88a3cc936b69bc9c21f8f958"
    ):
        raise ValueError(
            "Expected v3 Half with 448 frames of internal padding and signal combined"
        )
    if not 1 <= a.rank <= 512:
        raise ValueError("Invalid rank")
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(raw, 0))
    g = model.subgraphs[0]
    ops = g.operators

    def typ(op):
        c = model.operatorCodes[op.opcodeIndex]
        return max(int(c.builtinCode), int(c.deprecatedBuiltinCode))

    # find DQ outputs from exact weight tensors
    dqmap = {}
    for op in ops:
        if (
            typ(op) == int(s.BuiltinOperator.DEQUANTIZE)
            and len(op.inputs) == 1
            and len(op.outputs) == 1
        ):
            dqmap[int(op.inputs[0])] = int(op.outputs[0])
    # Selected pair, including bias row in encoder factor.
    wi, wo, bi = 92, 148, 147
    ai, bo = wi, wo

    def get(ti):
        t = g.tensors[ti]
        buf = model.buffers[t.buffer].data
        sh = tuple(map(int, t.shape))
        dt = (
            np.int8
            if int(t.type) == int(s.TensorType.INT8)
            else (
                np.float16 if int(t.type) == int(s.TensorType.FLOAT16) else np.float32
            )
        )
        x = np.frombuffer(bytes(buf), dtype=dt).reshape(sh).astype(np.float64)
        if dt == np.int8:
            q = t.quantization
            axis = int(q.quantizedDimension)
            shape = [1] * len(sh)
            shape[axis] = len(q.scale)
            x = x * np.asarray(q.scale).reshape(shape)
        return x

    A = get(ai).reshape(512, -1).T
    B = get(bo).reshape(-1, 512)
    bias = get(bi).reshape(-1)
    A = np.vstack([A, bias])
    # Fit the decoder to measured hidden-state second moments. Mix in an
    # isotropic encoder-input prior for directions missing from calibration.
    payload = Path(__file__).with_name("calibration.txt").read_text()
    H = (
        np.frombuffer(zlib.decompress(base64.b64decode(payload)), np.int8)
        .reshape(112, 512)
        .astype(np.float64)
    )
    H *= np.linalg.norm(A) / np.linalg.norm(H)
    Q2, R2 = np.linalg.qr(B, mode="reduced")
    gram = A.T @ A + 4 * (H.T @ H)
    eig, U = np.linalg.eigh(R2 @ gram @ R2.T)
    r = a.rank
    u = U[:, ::-1][:, :r].copy()
    # Canonical signs for reproducibility.
    u *= np.sign(u[np.argmax(abs(u), axis=0), np.arange(r)])
    scale = eig[::-1][:r] ** 0.25
    nb = (Q2 @ u) * scale
    na = (A @ (R2.T @ u)) / scale
    # encode encoder factor last row as original conv bias; decoder has no bias row
    ash = tuple(map(int, g.tensors[ai].shape))
    bsh = tuple(map(int, g.tensors[bo].shape))
    print("tensors", ai, ash, bo, bsh, "bias", bi, "rank", r)

    def set_int8(ti, x, axis):
        t = g.tensors[ti]
        sh = tuple(map(int, t.shape))
        x = x.reshape(sh).astype(np.float32)
        moved = np.moveaxis(x, axis, 0).reshape(sh[axis], -1)
        mx = np.max(np.abs(moved), axis=1)
        scales = np.where(mx == 0, 1, mx / 127).astype(np.float32)
        q = np.clip(np.rint(moved / scales[:, None]), -127, 127).astype(np.int8)
        q = np.moveaxis(q.reshape(sh), 0, axis)
        model.buffers[t.buffer].data = np.frombuffer(q.tobytes(), dtype=np.uint8).copy()
        t.type = int(s.TensorType.INT8)
        z = s.QuantizationParametersT()
        z.scale = scales
        z.zeroPoint = np.zeros(len(scales), dtype=np.int64)
        z.quantizedDimension = axis
        t.quantization = z

    # adjust output dimensions for rank, factor storage convention
    for ti, x in [
        (wi, na[:-1].T.reshape(r, 5, 5, 256)),
        (wo, nb.reshape(256, 5, 5, r)),
    ]:
        g.tensors[ti].shape = np.array(x.shape, dtype=np.int32)
        set_int8(ti, x, 0)
    for ti in [wi, wo]:
        t = g.tensors[ti]
        d = g.tensors[dqmap[ti]]
        d.shape = t.shape.copy()
        for v in (t, d):
            if v.shapeSignature is not None:
                v.shapeSignature = v.shape.copy()
    t = g.tensors[bi]
    t.shape = np.array([r], dtype=np.int32)
    model.buffers[t.buffer].data = na[-1].astype("<f4").view(np.uint8)
    hidden = next(
        int(op.outputs[0])
        for op in ops
        if typ(op) == s.BuiltinOperator.CONV_2D and op.inputs[1] == dqmap[wi]
    )
    assert any(
        typ(op) == s.BuiltinOperator.TRANSPOSE_CONV
        and list(op.inputs[1:3]) == [dqmap[wo], hidden]
        for op in ops
    )
    t = g.tensors[hidden]
    for key in ("shape", "shapeSignature"):
        dims = getattr(t, key)
        if dims is not None:
            dims = dims.copy()
            dims[-1] = r
            setattr(t, key, dims)

    b = flatbuffers.Builder(1024)
    b.Finish(model.Pack(b), file_identifier=b"TFL3")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_bytes(bytes(b.Output()))
    print(a.output)


if __name__ == "__main__":
    main()
