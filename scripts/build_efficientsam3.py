"""Build the EV-M text-prompted segmentation ONNX graphs and weight-only variants."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto
import onnxruntime as ort
from onnxruntime.quantization import QuantFormat
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer,
)
import torch

p = argparse.ArgumentParser()
p.add_argument("--upstream", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
args = p.parse_args()
upstream = args.upstream.resolve()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(upstream / "sam3"), str(upstream), str(upstream / "sam3/efficientsam3_examples")]
from export_onnx_open_vocab import TextEncoderWrapper, VisionDecoderWrapper, IMGSZ
from sam3.model_builder import build_efficientsam3_image_model
from sam3.model.data_misc import FindStage
from sam3.model import box_ops

class SegmentationWrapper(VisionDecoderWrapper):
    def forward(self, pixel_values, language_features, language_mask, language_embeds):
        backbone = self.model.backbone.forward_image(pixel_values)
        backbone.update(language_features=language_features, language_mask=language_mask,
                        language_embeds=language_embeds)
        stage = FindStage(img_ids=torch.zeros(1, dtype=torch.long, device=pixel_values.device),
                          text_ids=torch.zeros(1, dtype=torch.long, device=pixel_values.device),
                          input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                          input_points=None, input_points_mask=None)
        outputs = self.model.forward_grounding(
            backbone_out=backbone, find_input=stage,
            geometric_prompt=self.model._get_dummy_prompt(num_prompts=1), find_target=None)
        scores = (outputs["pred_logits"].sigmoid() *
                  outputs["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
        return box_ops.box_cxcywh_to_xyxy(outputs["pred_boxes"]), scores, outputs["pred_masks"]

def export(module, inputs, path, names, outputs):
    with torch.no_grad():
        torch.onnx.export(module, inputs, str(path), input_names=names,
                          output_names=outputs, opset_version=21, dynamo=False)
    onnx.checker.check_model(str(path))

def quantize(src, dst, bits):
    config = DefaultWeightOnlyQuantConfig(
        block_size=32, is_symmetric=True, bits=bits,
        quant_format=QuantFormat.QOperator, op_types_to_quantize=("MatMul", "Gather") if bits == 4 else ("MatMul",))
    source = onnx.load(str(src))
    initializers = {i.name: i for i in source.graph.initializer}
    exclude = [n.name for n in source.graph.node if n.op_type == "Gather"
               and (n.input[0] not in initializers or
                    initializers[n.input[0]].data_type != TensorProto.FLOAT or
                    len(initializers[n.input[0]].dims) != 2 or
                    np.prod(initializers[n.input[0]].dims) < 4096)]
    q = MatMulNBitsQuantizer(source, algo_config=config, nodes_to_exclude=exclude)
    q.process()
    model = q.model.model
    # Compress remaining convolution kernels with symmetric per-output-channel
    # INT8 storage. INT4 variant is mixed INT4/INT8, not a fully INT4 graph.
    graph = model.graph
    from collections import Counter
    consumers = Counter(i for n in graph.node for i in n.input)
    conv_weights = {n.input[1] for n in graph.node if n.op_type == "Conv" and len(n.input) > 1}
    if bits == 8:
        conv_weights |= {n.input[0] for n in graph.node if n.op_type == "Gather" and len(n.input) > 1}
    prefix = []
    for weight in list(graph.initializer):
        if weight.name not in conv_weights or consumers[weight.name] != 1:
            continue
        x = numpy_helper.to_array(weight)
        if x.dtype != np.float32 or x.ndim < 2 or x.size < 256:
            continue
        axes = tuple(range(1, x.ndim))
        scale = np.maximum(np.max(np.abs(x), axis=axes) / 127, 1e-12).astype(np.float32)
        values = np.clip(np.round(x / scale.reshape((-1,) + (1,) * (x.ndim - 1))), -127, 127).astype(np.int8)
        name = weight.name
        graph.initializer.remove(weight)
        graph.initializer.extend([
            numpy_helper.from_array(values, name + "__q8"),
            numpy_helper.from_array(scale, name + "__scale"),
            numpy_helper.from_array(np.zeros(scale.shape, dtype=np.int8), name + "__zero")])
        prefix.append(helper.make_node("DequantizeLinear",
            [name + "__q8", name + "__scale", name + "__zero"], [name], axis=0))
    for node in reversed(prefix):
        graph.node.insert(0, node)
    onnx.save_model(model, str(dst))
    onnx.checker.check_model(str(dst))
    assert any(n.op_type in {"MatMulNBits", "GatherBlockQuantized"} for n in graph.node), dst

def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

torch.manual_seed(7)
torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
# Upstream checkpoint loader tolerates missing keys. Fail rather than shipping
# randomly initialized trainable tensors.
original_load = torch.nn.Module.load_state_dict
def checked_load(self, state_dict, *a, **kw):
    result = original_load(self, state_dict, *a, **kw)
    if type(self).__name__ == "Sam3Image":
        missing = set(result.missing_keys) & dict(self.named_parameters()).keys()
        if missing:
            raise RuntimeError(f"Missing checkpoint parameters: {sorted(missing)}")
    return result
torch.nn.Module.load_state_dict = checked_load
model = build_efficientsam3_image_model(
    checkpoint_path=str(args.checkpoint.resolve()), backbone_type="efficientvit",
    model_name="b1", text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16,
    load_from_HF=False, device="cpu", enable_segmentation=True).eval()
torch.nn.Module.load_state_dict = original_load
text = TextEncoderWrapper(model.backbone.language_backbone).eval()
vision = SegmentationWrapper(model).eval()
# Use real tokenizer and a deterministic input. This is a numerical smoke test,
# not a dataset-level segmentation quality benchmark.
tokens = model.backbone.language_backbone.tokenizer(["person"], context_length=16)
if not isinstance(tokens, torch.Tensor):
    raise TypeError("Unexpected tokenizer result")
tokens = tokens[:, :16].to(dtype=torch.long)
assert tuple(tokens.shape) == (1, 16), tokens.shape
pixels = torch.rand(1, 3, IMGSZ, IMGSZ) * 2 - 1
with torch.no_grad():
    mask, features, embeds = text(tokens)
    reference = [t.detach().numpy() for t in vision(pixels, features, mask, embeds)]
    text_reference = [t.detach().numpy() for t in (mask, features, embeds)]
fp = out.parent / "fp32"
fp.mkdir(exist_ok=True)
names = ["text_encoder", "vision_decoder"]
export(text, (tokens,), fp / "text_encoder.onnx", ["tokenized_ids"],
       ["language_mask", "language_features", "language_embeds"])
export(vision, (pixels, features, mask, embeds), fp / "vision_decoder.onnx",
       ["pixel_values", "language_features", "language_mask", "language_embeds"],
       ["boxes", "scores", "mask_logits"])
del model, text, vision

def infer(paths):
    t = session(paths[0])
    language = dict(zip([x.name for x in t.get_outputs()], t.run(None, {"tokenized_ids": tokens.numpy()})))
    del t
    v = session(paths[1])
    inputs = dict(language, pixel_values=pixels.numpy())
    result = v.run(None, {i.name: inputs[i.name] for i in v.get_inputs()})
    return language, result

base_paths = [fp / (name + ".onnx") for name in names]
base_language, base = infer(base_paths)
for a, b in zip(reference, base):
    assert a.shape == b.shape and np.isfinite(b).all()
    np.testing.assert_allclose(a, b, atol=0.1, rtol=0.1)
report = {}
for bits in (8, 4):
    paths = [out / f"efficientsam3_evm_{name}_int{bits}.onnx" for name in names]
    for src, dst in zip(base_paths, paths):
        quantize(src, dst, bits)
        assert dst.stat().st_size < src.stat().st_size
    lang, results = infer(paths)
    assert np.array_equal(lang["language_mask"], base_language["language_mask"])
    errors = {}
    for name, a, b in zip(("boxes", "scores", "mask_logits"), base, results):
        assert a.shape == b.shape and np.isfinite(b).all()
        errors[name] = float(np.mean(np.abs(a - b)))
    report[f"int{bits}"] = {"bytes": sum(x.stat().st_size for x in paths),
                           "mean_absolute_error_vs_fp32": errors,
                           "files": {x.name: x.stat().st_size for x in paths}}
    print(json.dumps(report, indent=2))
# Preserve tokenizer vocabulary and upstream notices.
for pattern in ("bpe_simple_vocab_16e6.txt.gz",):
    matches = list(upstream.rglob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    shutil.copyfile(matches[0], out / pattern)
for source, name in [(upstream / "LICENSE", "LICENSE-EfficientSAM3.txt"),
                     (upstream / "sam3/LICENSE", "LICENSE-SAM3.txt")]:
    if source.is_file():
        shutil.copyfile(source, out / name)
(out / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
(out / "SHA256SUMS").write_text("".join(
    f"{hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()}  {path.name}\n"
    for path in sorted(out.iterdir()) if path.is_file() and path.name != "SHA256SUMS"))
