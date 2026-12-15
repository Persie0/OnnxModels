#!/usr/bin/env python3
"""Verify and benchmark exact ONNX graph optimizations against app models.

This tool only writes under the candidate output directory. Original manifest
models are never modified. The optimizer implementation is supplied by
optimize.py in this directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from optimize import optimize


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "assets" / "models.json"
DEFAULT_MODEL_DIR = ROOT / "work" / "models" / "image"
DEFAULT_OUTPUT = ROOT / "work" / "results" / "image"
DEFAULT_SEED = 20260830


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(entries: list[dict[str, Any]], model_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checked: list[dict[str, Any]] = []
    sha_to_entry: dict[str, dict[str, Any]] = {}
    report: dict[str, Any] = {"checked": 0, "missing": [], "sha_mismatch": [], "deduplicated_aliases": {}}
    for entry in entries:
        filename = entry.get("filename")
        if not filename:
            continue
        source = model_dir / filename
        if not source.is_file():
            report["missing"].append({"id": entry.get("id"), "filename": filename})
            continue
        actual = sha256(source)
        expected = entry.get("sha256")
        if actual.lower() != str(expected).lower():
            report["sha_mismatch"].append({"id": entry.get("id"), "filename": filename, "expected": expected, "actual": actual})
            continue
        report["checked"] += 1
        prior = sha_to_entry.get(actual)
        if prior:
            report["deduplicated_aliases"].setdefault(prior["id"], []).append(entry.get("id"))
            continue
        enriched = dict(entry)
        enriched["source_path"] = str(source)
        enriched["source_sha256"] = actual
        sha_to_entry[actual] = enriched
        checked.append(enriched)
    return checked, report


def input_spec(model: onnx.ModelProto) -> tuple[str, tuple[int, ...]]:
    initializer_names = {item.name for item in model.graph.initializer}
    inputs = [item for item in model.graph.input if item.name not in initializer_names]
    if len(inputs) != 1:
        raise ValueError(f"expected one runtime input, found {[i.name for i in inputs]}")
    item = inputs[0]
    dims: list[int] = []
    for dim in item.type.tensor_type.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            raise ValueError(f"dynamic or invalid input shape for {item.name}")
        dims.append(int(dim.dim_value))
    if len(dims) != 4:
        raise ValueError(f"expected NCHW rank-4 input, got {dims}")
    return item.name, tuple(dims)


def make_inputs(shape: tuple[int, ...], seed: int) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n, c, h, w = shape
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[None, None, :, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, None, None, :]
    ramp = np.broadcast_to((0.55 * x + 0.45 * y), (n, c, h, w)).copy()
    # Deterministic high-frequency/low-frequency texture mix, clipped to RGB range.
    checker = ((np.indices((h, w)).sum(axis=0) % 2).astype(np.float32))[None, None]
    texture = np.broadcast_to((0.5 * ramp + 0.3 * checker + 0.2 * rng.random(shape, dtype=np.float32)), shape).copy()
    random_input = rng.random(shape, dtype=np.float32)
    return [("ramp", ramp), ("texture", np.clip(texture, 0.0, 1.0)), ("random", random_input)]


def make_session(path: Path) -> tuple[ort.InferenceSession, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return session, (time.perf_counter() - start) * 1000.0


def run_model(model_id: str, entry: dict[str, Any], optimize, out_dir: Path, seed: int, warmups: int, repeats: int) -> dict[str, Any]:
    source = Path(entry["source_path"])
    candidate = out_dir / f"{source.stem}.optimized.onnx"
    row: dict[str, Any] = {
        "id": model_id,
        "filename": source.name,
        "source": str(source),
        "source_sha256": entry["source_sha256"],
        "expected_sha256": entry.get("sha256"),
        "source_bytes": source.stat().st_size,
        "candidate": str(candidate),
        "status": "running",
    }
    try:
        model = onnx.load(str(source), load_external_data=True)
        onnx.checker.check_model(model, full_check=True)
        try:
            input_name, shape = input_spec(model)
        except ValueError as exc:
            if "dynamic or invalid input shape" in str(exc):
                row["status"] = "skipped"
                row["skip_reason"] = "dynamic input shape; static tile comparison is not applicable"
                return row
            raise
        row["input_name"] = input_name
        row["input_shape"] = list(shape)
        row["source_node_count"] = len(model.graph.node)
        candidate.parent.mkdir(parents=True, exist_ok=True)
        transforms = optimize(source, candidate)
        if not candidate.is_file():
            raise RuntimeError("optimize() returned without creating a candidate")
        optimized_model = onnx.load(str(candidate), load_external_data=True)
        onnx.checker.check_model(optimized_model, full_check=True)
        optimized_input_name, optimized_shape = input_spec(optimized_model)
        if optimized_shape != shape:
            raise ValueError(f"optimized input shape changed: {shape} -> {optimized_shape}")
        row["optimized_node_count"] = len(optimized_model.graph.node)

        source_sess, source_load_ms = make_session(source)
        optimized_sess, optimized_load_ms = make_session(candidate)
        source_inputs = source_sess.get_inputs()
        optimized_inputs = optimized_sess.get_inputs()
        source_outputs = source_sess.get_outputs()
        optimized_outputs = optimized_sess.get_outputs()
        if len(source_inputs) != len(optimized_inputs) or len(source_outputs) != len(optimized_outputs):
            raise ValueError("input/output count changed in optimized session")
        for before, after in zip(source_inputs, optimized_inputs):
            if (before.name, before.shape, before.type) != (after.name, after.shape, after.type):
                raise ValueError(f"input metadata changed: {before.name}/{before.shape}/{before.type} -> {after.name}/{after.shape}/{after.type}")
        if source_inputs[0].type != "tensor(float)":
            row["status"] = "skipped"
            row["skip_reason"] = f"unsupported input dtype for float32 patterns: {source_inputs[0].type}"
            return row
        for before, after in zip(source_outputs, optimized_outputs):
            if (before.name, before.shape, before.type) != (after.name, after.shape, after.type):
                raise ValueError(f"output metadata changed: {before.name}/{before.shape}/{before.type} -> {after.name}/{after.shape}/{after.type}")
        row["ort_version"] = ort.__version__
        row["providers"] = source_sess.get_providers()
        row["output_names"] = [x.name for x in source_outputs]
        row["timing_ms"] = {"source_session_load": source_load_ms, "optimized_session_load": optimized_load_ms}
        row["size_bytes"] = {"source": source.stat().st_size, "optimized": candidate.stat().st_size}
        row["size_delta_bytes"] = candidate.stat().st_size - source.stat().st_size
        row["transforms"] = transforms

        inputs = make_inputs(shape, seed)
        output_reports = []
        max_abs_all = 0.0
        for pattern, tensor in inputs:
            source_feed = {input_name: tensor}
            optimized_feed = {optimized_input_name: tensor}
            for _ in range(warmups):
                source_sess.run(None, source_feed)
                optimized_sess.run(None, optimized_feed)
            source_times: list[float] = []
            optimized_times: list[float] = []
            errors: list[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                expected = source_sess.run(None, source_feed)
                source_times.append((time.perf_counter() - start) * 1000.0)
                start = time.perf_counter()
                actual = optimized_sess.run(None, optimized_feed)
                optimized_times.append((time.perf_counter() - start) * 1000.0)
                if len(expected) != len(actual):
                    raise ValueError(f"output count changed: {len(expected)} -> {len(actual)}")
                for idx, (a, b) in enumerate(zip(expected, actual)):
                    if a.shape != b.shape or a.dtype != b.dtype:
                        raise ValueError(f"output {idx} metadata changed: {a.shape}/{a.dtype} -> {b.shape}/{b.dtype}")
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError(f"output {idx} contains non-finite values")
                    error = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)), initial=0.0))
                    errors.append(error)
                    max_abs_all = max(max_abs_all, error)
            output_reports.append({
                "pattern": pattern,
                "shape": list(expected[0].shape),
                "max_abs_error": max(errors, default=0.0),
                "source_inference_ms_mean": float(np.mean(source_times)),
                "optimized_inference_ms_mean": float(np.mean(optimized_times)),
                "source_inference_ms_min": min(source_times),
                "optimized_inference_ms_min": min(optimized_times),
            })
        row["outputs"] = output_reports
        row["max_abs_error"] = max_abs_all
        row["seed"] = seed
        row["patterns"] = [name for name, _ in inputs]
        row["warmups_per_pattern"] = warmups
        row["repeats_per_pattern"] = repeats
        row["candidate_sha256"] = sha256(candidate)
        row["status"] = "passed" if max_abs_all <= 1e-6 else "parity_failed"
        if row["status"] == "parity_failed":
            row["error"] = "Maximum absolute error exceeds 1e-6"
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", action="append", help="Model id; repeat to select multiple IDs")
    parser.add_argument("--all", action="store_true", help="Process all available unique source models")
    parser.add_argument("--include-heavy", action="store_true", help="Do not skip sources larger than --max-model-mb")
    parser.add_argument("--max-model-mb", type=float, default=80.0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups must be >=0 and --repeats must be >=1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("ORT_NUM_THREADS", "1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise ValueError("Manifest root must be a list")
    checked, verification = verify_manifest(manifest, args.model_dir)
    if verification["sha_mismatch"]:
        raise RuntimeError(f"Source SHA-256 mismatch; refusing to optimize: {verification['sha_mismatch']}")

    selected_ids = set(args.model or [])
    if selected_ids:
        unknown = selected_ids - {entry.get("id") for entry in manifest}
        if unknown:
            raise ValueError(f"Unknown model ids: {sorted(unknown)}")
        selected_sha = {entry.get("sha256") for entry in manifest if entry.get("id") in selected_ids}
        checked = [entry for entry in checked if entry["source_sha256"] in selected_sha]
    # Default and --all both cover every available verified unique model. The
    # optimizer will report dynamic/unsupported shapes as explicit skips.

    if not args.include_heavy:
        limit = args.max_model_mb * 1024 * 1024
        checked = [entry for entry in checked if Path(entry["source_path"]).stat().st_size <= limit]

    summary: dict[str, Any] = {
        "manifest": str(args.manifest),
        "model_dir": str(args.model_dir),
        "output_dir": str(args.output_dir),
        "environment": {"python": sys.version, "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "verification": verification,
        "selected_unique_models": len(checked),
        "results": [],
    }
    summary_path = args.output_dir / "summary.json"
    print(
        f"Manifest verification: {verification['checked']} files matched SHA-256; "
        f"{len(verification['missing'])} unavailable; {len(verification['sha_mismatch'])} hash mismatches.",
        flush=True,
    )
    print(f"Selected {len(checked)} unique verified sources for CPU validation.", flush=True)
    for i, entry in enumerate(checked, 1):
        print(f"[{i}/{len(checked)}] {entry['id']} ({entry['filename']})", flush=True)
        result = run_model(entry["id"], entry, optimize, args.output_dir, args.seed, args.warmups, args.repeats)
        summary["results"].append(result)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if result["status"] == "skipped":
            print(f"  skipped: {result.get('skip_reason')}", flush=True)
        else:
            print(f"  {result['status']}: nodes {result.get('source_node_count')} -> {result.get('optimized_node_count')}; {result.get('max_abs_error', result.get('error'))}", flush=True)
    attempted = [r for r in summary["results"] if r["status"] != "skipped"]
    if attempted and all(r["status"] == "passed" for r in attempted):
        summary["status"] = "passed_with_skips" if verification["missing"] or any(r["status"] == "skipped" for r in summary["results"]) else "passed"
    else:
        summary["status"] = "incomplete_or_failed"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path} ({summary['status']})")
    return 0 if summary["status"] in {"passed", "passed_with_skips"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
