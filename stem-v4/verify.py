#!/usr/bin/env python3
"""Validate and benchmark the Stem five-stem TFLite model(s).

Runs sessions sequentially to bound peak memory. Defaults mirror the Android
app's eight-second, 44.1 kHz stereo inference window and two CPU threads.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf


SAMPLE_RATE = 44_100
STEM_TENSORS = {
    "vocals": "strided_slice_18",
    "drums": "strided_slice_38",
    "bass": "strided_slice_48",
    "piano": "strided_slice_28",
    "other": "strided_slice_58",
}


def make_input(seconds: float) -> np.ndarray:
    """Deterministic, stereo asymmetric musical mixture with transients/silence."""
    frames = round(seconds * SAMPLE_RATE)
    t = np.arange(frames, dtype=np.float32) / SAMPLE_RATE
    left = (
        0.19 * np.sin(2 * np.pi * 110.0 * t)
        + 0.11 * np.sin(2 * np.pi * 220.0 * t + 0.31)
        + 0.075 * np.sin(2 * np.pi * 440.0 * t + 0.83)
        + 0.04 * np.sin(2 * np.pi * (330.0 * t + 7.0 * t * t))
    )
    right = (
        0.17 * np.sin(2 * np.pi * 146.83 * t + 0.57)
        + 0.10 * np.sin(2 * np.pi * 293.66 * t + 1.1)
        + 0.06 * np.sin(2 * np.pi * 587.33 * t + 0.2)
        + 0.035 * np.sin(2 * np.pi * (392.0 * t + 4.0 * t * t))
    )
    # Short decaying broadband clicks at an irregular beat-like cadence.
    impulses = np.zeros(frames, dtype=np.float32)
    for onset in np.arange(0.37, seconds, 0.73):
        i = int(onset * SAMPLE_RATE)
        length = min(int(0.035 * SAMPLE_RATE), frames - i)
        if length > 0:
            impulses[i : i + length] += np.float32(0.32) * np.exp(
                -np.arange(length, dtype=np.float32) / (0.006 * SAMPLE_RATE)
            )
    left += impulses
    right += np.roll(impulses, 173) * np.float32(0.71)
    # A quiet section checks stable outputs around low-energy input.
    left[int(frames * 0.46) : int(frames * 0.49)] = 0
    right[int(frames * 0.46) : int(frames * 0.49)] = 0
    return np.stack((left, right), axis=1).astype(np.float32, copy=False)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
            SAMPLE_RATE, 2, 2, "NONE"
        ):
            raise ValueError("--wav must be uncompressed PCM16 stereo at 44,100 Hz")
        raw = wav.readframes(wav.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2")
    if pcm.size == 0 or pcm.size % 2:
        raise ValueError("WAV must contain non-empty stereo frames")
    return (pcm.reshape(-1, 2).astype(np.float32) / np.float32(32768.0)).copy()


def make_interpreter(path: Path, threads: int) -> tf.lite.Interpreter:
    # TensorFlow's Python wheel registers Select TF Ops (Flex) alongside TFLite.
    return tf.lite.Interpreter(
        model_path=str(path), num_threads=threads, experimental_preserve_all_tensors=False
    )


def run_model(path: Path, audio: np.ndarray, threads: int, warmups: int, repeats: int) -> dict[str, Any]:
    interpreter = make_interpreter(path, threads)
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    if len(inputs) != 1:
        raise ValueError(f"Expected 1 input tensor, found {len(inputs)}")
    input_detail = inputs[0]
    shape = tuple(int(d) for d in audio.shape)
    if tuple(input_detail["shape"]) != shape:
        signature = tuple(int(d) for d in input_detail["shape_signature"])
        fixed_signature = all(d >= 0 for d in signature)
        interpreter.resize_tensor_input(input_detail["index"], shape, strict=fixed_signature)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    if input_detail["dtype"] != np.float32:
        raise ValueError(f"Input must be float32; got {input_detail['dtype']}")
    if tuple(interpreter.get_input_details()[0]["shape"]) != shape:
        raise ValueError(f"Input shape mismatch: expected {shape}, got {interpreter.get_input_details()[0]['shape']}")
    outputs = interpreter.get_output_details()
    if len(outputs) != 5:
        raise ValueError(f"Expected exactly 5 outputs, found {len(outputs)}")
    bad_dtype = [d["name"] for d in outputs if d["dtype"] != np.float32]
    if bad_dtype:
        raise ValueError(f"All five outputs must be float32; wrong dtype: {bad_dtype}")
    interpreter.set_tensor(input_detail["index"], audio)

    by_name = {d["name"]: d for d in interpreter.get_output_details()}
    missing = {name for name in STEM_TENSORS.values()} - by_name.keys()
    if missing:
        raise ValueError(f"Missing expected output tensor(s): {sorted(missing)}; got {list(by_name)}")

    def invoke() -> dict[str, np.ndarray]:
        interpreter.invoke()
        values = {stem: interpreter.get_tensor(by_name[tensor]["index"]) for stem, tensor in STEM_TENSORS.items()}
        wrong_shapes = {stem: list(value.shape) for stem, value in values.items() if value.shape != shape}
        if wrong_shapes:
            raise ValueError(f"All five output values must match input shape {shape}; got {wrong_shapes}")
        return values

    for _ in range(warmups):
        invoke()
    timings: list[float] = []
    values: dict[str, np.ndarray] = {}
    for _ in range(repeats):
        start = time.perf_counter()
        values = invoke()
        timings.append(time.perf_counter() - start)

    report: dict[str, Any] = {
        "model": str(path),
        "input": {"name": input_detail["name"], "shape": list(shape), "dtype": str(input_detail["dtype"])},
        "threads": threads,
        "timing_seconds": {"runs": timings, "mean": float(np.mean(timings)), "min": min(timings)},
        "stems": {},
        "_values": values,
    }
    for stem, value in values.items():
        flat = np.asarray(value, dtype=np.float32).reshape(-1)
        energy = float(np.mean(np.square(flat, dtype=np.float64)))
        report["stems"][stem] = {
            "tensor": STEM_TENSORS[stem],
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "finite": bool(np.isfinite(value).all()),
            "rms": math.sqrt(energy),
            "peak_abs": float(np.max(np.abs(flat))) if flat.size else 0.0,
            "samples": int(flat.size),
        }
    del interpreter
    return report


def compare(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    rows = {}
    for stem in STEM_TENSORS:
        a = reference["_values"][stem].astype(np.float64, copy=False)
        b = candidate["_values"][stem].astype(np.float64, copy=False)
        if a.shape != b.shape:
            rows[stem] = {"shape_match": False, "reference_shape": list(a.shape), "candidate_shape": list(b.shape)}
            continue
        delta = b - a
        ref_energy = float(np.mean(a * a))
        err_energy = float(np.mean(delta * delta))
        rows[stem] = {
            "shape_match": True,
            "max_abs_error": float(np.max(np.abs(delta))),
            "rmse": math.sqrt(err_energy),
            "snr_db": 10.0 * math.log10(ref_energy / err_energy) if err_energy > 0 and ref_energy > 0 else None,
        }
    return rows


def public_result(report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if not key.startswith("_")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="baseline TFLite model")
    parser.add_argument("--candidate", type=Path, help="optional candidate TFLite model to compare")
    parser.add_argument("--wav", type=Path, help="optional PCM16 stereo 44.1 kHz fixture (otherwise deterministic synthetic mixture)")
    parser.add_argument("--seconds", type=float, default=8.0, help="input duration (default mirrors app: 8 seconds)")
    parser.add_argument("--threads", type=int, default=2, help="TFLite CPU threads (keep at 1 or 2 for safe memory use)")
    parser.add_argument("--warmups", type=int, default=0, help="warmup invocations per model")
    parser.add_argument("--repeats", type=int, default=1, help="timed invocations per model")
    parser.add_argument("--max-abs-error", type=float, help="fail if any candidate output exceeds this max absolute error versus baseline")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    if args.seconds <= 0 or args.threads < 1 or args.repeats < 1 or args.warmups < 0:
        parser.error("seconds/threads/repeats must be positive; warmups must be nonnegative")
    if not args.model.is_file():
        parser.error(f"baseline model not found: {args.model}")
    if args.candidate and not args.candidate.is_file():
        parser.error(f"candidate model not found: {args.candidate}")

    if args.max_abs_error is not None and args.max_abs_error < 0:
        parser.error("max-abs-error must be nonnegative")
    audio = read_wav(args.wav) if args.wav else make_input(args.seconds)
    baseline = run_model(args.model, audio, args.threads, args.warmups, args.repeats)
    result: dict[str, Any] = {
        "tensorflow_version": tf.__version__,
        "sample_rate": SAMPLE_RATE,
        "input_rms": float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))),
        "baseline": public_result(baseline),
    }
    failures: list[str] = []
    for stem, data in baseline["stems"].items():
        if not data["finite"]:
            failures.append(f"baseline {stem} contains non-finite samples")
        if data["samples"] != audio.shape[0] * 2:
            failures.append(f"baseline {stem} shape/sample count does not match input frames")
        if data["rms"] <= 0:
            failures.append(f"baseline {stem} has zero energy on the fixture")
    if args.candidate:
        candidate = run_model(args.candidate, audio, args.threads, args.warmups, args.repeats)
        result["candidate"] = public_result(candidate)
        result["comparison_candidate_minus_baseline"] = compare(baseline, candidate)
        for stem, data in candidate["stems"].items():
            if not data["finite"]:
                failures.append(f"candidate {stem} contains non-finite samples")
            if data["samples"] != audio.shape[0] * 2:
                failures.append(f"candidate {stem} shape/sample count does not match input frames")
            if data["rms"] <= 0:
                failures.append(f"candidate {stem} has zero energy on the fixture")
        if args.max_abs_error is not None:
            for stem, data in result["comparison_candidate_minus_baseline"].items():
                if not data.get("shape_match") or data["max_abs_error"] > args.max_abs_error:
                    failures.append(f"candidate {stem} exceeded max abs error {args.max_abs_error}")
    result["passed"] = not failures
    result["failures"] = failures
    print(json.dumps(result, indent=2 if args.json else None, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
