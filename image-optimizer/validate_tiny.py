#!/usr/bin/env python3
"""Optimize and validate all six video2x and two WebSR manifest models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

from optimize import optimize


EXPECTED_IDS = {
    "video2xfast_rl", "video2xfast_an", "video2xfast_3d",
    "video2xbalanced_rl", "video2xbalanced_an", "video2xbalanced_3d",
    "websr2xstandard", "websr2xdetail",
}
SHAPES = ((5, 7), (17, 11), (128, 128))


def tiny_entries(manifest_path: Path) -> list[dict]:
    entries = json.loads(manifest_path.read_text())
    by_id = {}
    for entry in entries:
        if entry.get("id") not in EXPECTED_IDS:
            continue
        old = by_id.get(entry["id"])
        if old and (old["filename"], old["sha256"], old["byteSize"]) != (entry["filename"], entry["sha256"], entry["byteSize"]):
            raise ValueError(f"Conflicting manifest entries for {entry['id']}")
        by_id[entry["id"]] = entry
    if set(by_id) != EXPECTED_IDS:
        raise ValueError(f"Manifest must contain exactly the 8 expected tiny models; missing={sorted(EXPECTED_IDS-set(by_id))}, extra={sorted(set(by_id)-EXPECTED_IDS)}")
    return [by_id[key] for key in sorted(EXPECTED_IDS)]


def resolve_and_verify_sources(entries: list[dict], model_dir: Path, app_root: Path) -> list[tuple[dict, Path]]:
    resolved = []
    for entry in entries:
        filename = entry.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"Invalid model filename for {entry.get('id')}")
        candidates = [model_dir / filename]
        asset_path = entry.get("assetPath")
        if asset_path:
            candidates.append(app_root / asset_path)
        source = next((candidate for candidate in candidates if candidate.is_file()), None)
        if source is None:
            raise FileNotFoundError(f"Missing model {entry['id']} ({filename}); searched: {', '.join(map(str, candidates))}")
        expected_size, expected_hash = entry.get("byteSize"), entry.get("sha256")
        if not isinstance(expected_size, int) or not re.fullmatch(r"[0-9a-f]{64}", str(expected_hash)):
            raise ValueError(f"Invalid expected byteSize/SHA-256 in manifest for {entry['id']}")
        data = source.read_bytes()
        actual_hash = hashlib.sha256(data).hexdigest()
        if len(data) != expected_size or actual_hash != expected_hash:
            raise ValueError(f"Manifest verification failed for {entry['id']}: bytes {len(data)}/{expected_size}, SHA-256 {actual_hash}/{expected_hash}")
        resolved.append((entry, source))
    return resolved


def _validate_signature(original: ort.InferenceSession, candidate: ort.InferenceSession, model_id: str) -> tuple[str, str]:
    for which, left, right in (("input", original.get_inputs(), candidate.get_inputs()), ("output", original.get_outputs(), candidate.get_outputs())):
        sig_a = [(item.name, item.type, item.shape) for item in left]
        sig_b = [(item.name, item.type, item.shape) for item in right]
        if sig_a != sig_b:
            raise AssertionError(f"{model_id}: {which} signature changed: {sig_a} != {sig_b}")
    if len(original.get_inputs()) != 1 or len(original.get_outputs()) != 1:
        raise AssertionError(f"{model_id}: expected exactly one named input and output")
    inp, out = original.get_inputs()[0], original.get_outputs()[0]
    if inp.type != "tensor(float)" or out.type != "tensor(float)":
        raise AssertionError(f"{model_id}: expected float input/output, got {inp.type} -> {out.type}")
    return inp.name, out.name


def validate_models(model_dir: Path, output_dir: Path, manifest_path: Path) -> list[dict]:
    app_root = manifest_path.resolve().parent.parent
    entries = tiny_entries(manifest_path)
    sources = resolve_and_verify_sources(entries, model_dir, app_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for entry, source_path in sources:
        model_id = entry["id"]
        candidate = output_dir / entry["filename"]
        report = optimize(source_path, candidate)
        source = ort.InferenceSession(str(source_path), providers=["CPUExecutionProvider"])
        target = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
        input_name, output_name = _validate_signature(source, target, model_id)
        rng = np.random.default_rng(20260619)
        shape_results = []
        for height, width in SHAPES:
            value = rng.uniform(-1, 1, (1, 3, height, width)).astype(np.float32)
            left = source.run([output_name], {input_name: value})
            right = target.run([output_name], {input_name: value})
            if len(left) != 1 or len(right) != 1:
                raise AssertionError(f"{model_id}: output count changed")
            a, b = left[0], right[0]
            if a.shape != b.shape:
                raise AssertionError(f"{model_id}: output shape changed for {height}x{width}: {a.shape} != {b.shape}")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise AssertionError(f"{model_id}: non-finite output for {height}x{width}")
            np.testing.assert_array_equal(a, b, err_msg=f"{model_id} mismatch for {height}x{width}")
            shape_results.append({"input": [1, 3, height, width], "output": list(a.shape), "bit_identical": True, "finite": True})
        results.append({
            "id": model_id,
            "model": entry["filename"],
            "source_sha256": report["source_sha256"],
            "candidate_sha256": report["destination_sha256"],
            "expected_sha256": entry["sha256"],
            "source_bytes": source_path.stat().st_size,
            "candidate_bytes": candidate.stat().st_size,
            "changes": report["changes"],
            "cache_key": report["cache_key"],
            "inputs": [{"name": item.name, "type": item.type, "shape": item.shape} for item in source.get_inputs()],
            "outputs": [{"name": item.name, "type": item.type, "shape": item.shape} for item in source.get_outputs()],
            "shapes": shape_results,
        })
        print(f"{model_id}: {report['changes']} | {source_path.stat().st_size} -> {candidate.stat().st_size} bytes | exact/finite at 5x7, 17x11, 128x128", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[2] / "assets" / "models.json")
    parser.add_argument("--model-dir", type=Path, default=Path("work/models/image"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/results/image/tiny"))
    args = parser.parse_args()
    results = validate_models(args.model_dir, args.output_dir, args.manifest)
    summary = {"models": results}
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Validated {len(results)} models. Summary: {summary_path}")


if __name__ == "__main__":
    main()
