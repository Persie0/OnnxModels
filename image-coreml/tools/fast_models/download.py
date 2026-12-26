#!/usr/bin/env python3
"""Download and verify the image enhancer's allowlisted ONNX release assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ALLOWED = {
    ("github.com", "Persie0", "Playground", "mobile-models-v1"),
    ("github.com", "Persie0", "OnnxModels", "v1"),
    ("github.com", "Persie0", "OnnxModels", "optimized-models-v1"),
    ("github.com", "Persie0", "OnnxModels", "optimized-models-v2"),
}
NAME = re.compile(r"[A-Za-z0-9_.-]+\.onnx\Z")

def allowed_url(url, filename):
    p = urlparse(url)
    parts = p.path.split("/")
    return (p.scheme == "https" and p.hostname == "github.com" and
            len(parts) == 7 and parts[1] == "Persie0" and parts[2] in {"Playground", "OnnxModels"} and
            parts[3:5] == ["releases", "download"] and
            (p.hostname, parts[1], parts[2], parts[5]) in ALLOWED and
            parts[6] == filename and NAME.fullmatch(filename) is not None and not p.query and not p.fragment)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[2] / "assets" / "models.json")
    ap.add_argument("--output", type=Path, default=Path("work/models/image"))
    ap.add_argument("--only", nargs="*", help="Optional manifest filenames to fetch")
    args = ap.parse_args()
    entries = json.loads(args.manifest.read_text())
    unique = {}
    for m in entries:
        fn, url = m.get("filename", ""), m.get("downloadUrl", "")
        if url and not m.get("assetPath"):
            if not allowed_url(url, fn):
                print(f"SKIP disallowed URL: {fn}", file=sys.stderr); continue
            old = unique.get(fn)
            if old and (old["downloadUrl"], old["sha256"], old["byteSize"]) != (url, m.get("sha256"), m.get("byteSize")):
                raise SystemExit(f"Conflicting manifest entries for {fn}")
            unique[fn] = m
    selected = [fn for fn in unique if not args.only or fn in args.only]
    failed = 0
    args.output.mkdir(parents=True, exist_ok=True)
    for fn in selected:
        m = unique[fn]
        expected_size, expected_hash = m.get("byteSize"), m.get("sha256")
        if not isinstance(expected_size, int) or not re.fullmatch(r"[0-9a-f]{64}", str(expected_hash)):
            print(f"FAIL {fn}: invalid manifest size/hash"); failed += 1; continue
        fd, tmp_name = tempfile.mkstemp(prefix=f".{fn}.", suffix=".part", dir=args.output)
        digest, size = hashlib.sha256(), 0
        try:
            req = Request(m["downloadUrl"], headers={"User-Agent": "fast-model-fetcher/1.0"})
            with os.fdopen(fd, "wb") as out, urlopen(req, timeout=60) as response:
                if response.status != 200: raise RuntimeError(f"HTTP {response.status}")
                while True:
                    block = response.read(1024 * 1024)
                    if not block: break
                    size += len(block); digest.update(block); out.write(block)
                out.flush(); os.fsync(out.fileno())
            actual_hash = digest.hexdigest()
            if size != expected_size or actual_hash != expected_hash:
                raise RuntimeError(f"verification failed (size {size}/{expected_size}, sha256 {actual_hash}/{expected_hash})")
            os.replace(tmp_name, args.output / fn)
            print(f"OK {fn} ({size} bytes, sha256 verified)", flush=True)
        except Exception as e:
            failed += 1
            try: os.unlink(tmp_name)
            except FileNotFoundError: pass
            print(f"FAIL {fn}: {e}", flush=True)
    print(f"Complete: {len(selected)-failed}/{len(selected)} verified; {failed} failed")
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
