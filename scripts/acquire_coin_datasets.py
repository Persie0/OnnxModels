#!/usr/bin/env python3
"""Download pinned, licensed coin datasets; no downloaded code is executed."""
import concurrent.futures
import contextlib
import hashlib
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import time
import zipfile
import requests

P = pathlib.Path
IMAGE = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DATA = IMAGE | {".json", ".jsonl", ".csv", ".xml", ".txt", ".yaml", ".yml", ".md", ".zip"}
LIMIT = 1700 * 1024**2
HF = {
    "eur-eurocoin-vision": ("3v3r51nc3/eurocoin-vision-dataset", "b13452e31062e0bf81320e22fc07ce7bb3eba047", "mit"),
    "idr-icekhoffi": ("IceKhoffi/idr-coins", "b3c835fb9250430e7289a4513c3cac17be7372b3", "mit"),
    "world-multicamera": ("irfanhossainsust/multi-camera-world-coin-dataset", "3c14042bf841123f65d41733ffa7f28c232e8038", "cc-by-4.0"),
}
MD = {
    "inr-cidcic": ("txn6vz28g9", 2),
    "inr-coin-currency": ("k49x47v732", 1),
    "bdt-numismatic-heritage": ("w5zspm82zd", 1),
}
RF = {
    "rf-usd-tatham": ("atathamuscoinsdataset", "u.s.-coins-dataset-a.tatham", 13, "CC BY 4.0"),
    "rf-eur-ec-detector": ("euro-currency", "ec_detector", 1, "CC BY 4.0"),
    "rf-jpy-fumaryu": ("fumaryu", "jp-coin-detect-pkvsf", 8, "CC BY 4.0"),
    "rf-cad-ryan-hu": ("ryan-hu-j7q6o", "canadian-coins", 2, "CC BY 4.0"),
    "rf-inr-prabu": ("prabu", "indian-coin", 1, "CC BY 4.0"),
    "rf-idr-chandras": ("chandras", "coin-rupiah-detection", 2, "Public Domain"),
    "rf-myr-ai": ("ai-si76y", "malaysian-coin-recognition-hk2l5-oo1pq", 13, "CC BY 4.0"),
    "rf-twd-project": ("project-gi8rw", "taiwan-coin-recognition", 1, "CC BY 4.0"),
    "rf-aed-coin-counter": ("imad-zyout-c1lq8", "coin-counter-qszf8", 3, "CC BY 4.0"),
}
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
def get_json(url):
    r = requests.get(url, headers={"Accept": "application/json", "User-Agent":"CoinScanner open dataset acquisition"}, timeout=60)
    r.raise_for_status()
    return r.json()
def fetch(url, path, expected=None, size=None):
    if not url.startswith("https://"): raise ValueError("Non HTTPS source")
    path.parent.mkdir(parents=True, exist_ok=True)
    for i in range(5):
        try:
            with requests.get(url, stream=True, timeout=(20,180), headers={"User-Agent":"CoinScanner open dataset acquisition"}) as r:
                if r.status_code == 429:
                    time.sleep(min(60, int(r.headers.get("Retry-After","20"))))
                    continue
                r.raise_for_status()
                if "text/html" in r.headers.get("Content-Type","").lower(): raise ValueError("Unexpected HTML")
                with path.open("wb") as f:
                    for part in r.iter_content(1024*1024): f.write(part)
            if size is not None and path.stat().st_size != int(size): raise ValueError("Size mismatch")
            if expected and sha(path).lower() != expected.lower(): raise ValueError("SHA256 mismatch")
            if path.stat().st_size < 1: raise ValueError("Empty file")
            return
        except (requests.RequestException, OSError, ValueError):
            path.unlink(missing_ok=True)
            if i == 4: raise RuntimeError("Download failed or checksum mismatch") from None
            time.sleep(2**i)
    raise RuntimeError("Rate limited")
def safe_name(n):
    if not n or n in (".","..") or "/" in n or "\\" in n or "\x00" in n: raise ValueError("Unsafe filename")
    return n
def nested_stats(p):
    with zipfile.ZipFile(p) as z:
        if z.testzip() is not None: raise ValueError("Invalid archive CRC")
        names = [x for x in z.infolist() if not x.is_dir()]
        for x in names:
            if x.filename.startswith("/") or ".." in P(x.filename).parts or stat.S_ISLNK(x.external_attr >> 16):
                raise ValueError("Unsafe archive entry")
        return {"files":len(names), "images":sum(P(x.filename).suffix.lower() in IMAGE for x in names)}
def hf_acquire(key, root):
    from huggingface_hub import HfApi, snapshot_download
    repo, rev, license_id = HF[key]
    api=HfApi()
    info=api.dataset_info(repo, revision=rev, files_metadata=True)
    if info.sha != rev or info.card_data.license != license_id: raise ValueError("HF license/revision mismatch")
    files=[f.rfilename for f in info.siblings if P(f.rfilename).suffix.lower() in DATA or P(f.rfilename).name.startswith("LICENSE")]
    if not files: raise ValueError("No data files")
    snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, local_dir=root, allow_patterns=files, token=False)
    for name in files:
        p=root/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size < 1: raise ValueError("Missing or unsafe HF file")
    shutil.rmtree(root/".cache", ignore_errors=True)
    return {"source":"https://huggingface.co/datasets/"+repo,"revision":rev,"license":license_id,"creator":repo.split("/")[0]}
def mendeley_acquire(key, root):
    did, v = MD[key]
    meta=get_json("https://data.mendeley.com/public-api/datasets/"+did)
    if meta.get("version") != v or meta.get("data_licence",{}).get("short_name") != "CC BY 4.0":
        raise ValueError("Mendeley version/license mismatch")
    files=meta.get("files",[])
    if not files: raise ValueError("Empty source file list")
    records=[]; jobs=[]; seen=set()
    for f in files:
        n=safe_name(f["filename"])
        if P(n).suffix.lower() not in DATA: raise ValueError("Unexpected file type; manual review needed")
        folder=safe_name(f.get("folder_id") or "root")
        d=f["content_details"]
        path=root/"original"/folder/n
        if path in seen: raise ValueError("Duplicate source path")
        seen.add(path)
        # Exact source hashes provided by the publisher are mandatory.
        expected=d.get("sha256_hash")
        if not expected or not re.fullmatch(r"[a-fA-F0-9]{64}",expected): raise ValueError("Missing source hash")
        records.append({"path":str(path.relative_to(root)),"file_id":f["id"],"sha256":expected,"size":int(d["size"])})
        jobs.append((d["download_url"],path,expected,d["size"]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for i,_ in enumerate(pool.map(lambda j:fetch(*j),jobs),1):
            if i%500==0: print(f"{key}: verified {i}/{len(jobs)} source files",flush=True)
    # Folder IDs preserve association of annotations with same-name images.
    (root/"source-file-manifest.json").write_text(json.dumps(records,indent=2))
    names=[" ".join(str(c.get(x,"")).strip() for x in ("first_name","last_name")).strip() for c in meta.get("contributors",[])]
    return {"source":f"https://data.mendeley.com/datasets/{did}/{v}","doi":meta["doi"]["id"],"title":meta["name"],"revision":v,"license":"CC BY 4.0","creator":names,"original_file_count":len(records)}
def github_acquire(root):
    rev="dbfaaa6c0d3d0677547039087055f03fb7c2ab64"
    p=root/"kaa-coins-dataset-original.zip"
    fetch("https://codeload.github.com/kaa/coins-dataset/zip/"+rev,p)
    with zipfile.ZipFile(p) as z:
        lic=[n for n in z.namelist() if n.rsplit("/",1)[-1].lower().startswith("license")]
        if not lic or not any("MIT" in z.read(n).decode(errors="replace") or "Permission is hereby granted" in z.read(n).decode(errors="replace") for n in lic):
            raise ValueError("MIT license not found")
    return {"source":"https://github.com/kaa/coins-dataset","revision":rev,"license":"MIT","creator":"kaa"}
def roboflow_acquire(key,root):
    token=os.environ.get("ROBOFLOW_API_KEY","")
    if not token: raise RuntimeError("ROBOFLOW_API_KEY not configured")
    from roboflow import Roboflow
    ws,slug,v,lic=RF[key]
    # Do not echo SDK output or exception bodies: signed URLs/API keys may be present.
    root.rmdir()  # SDK creates its own fresh destination
    with open(os.devnull,"w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        Roboflow(api_key=token).workspace(ws).project(slug).version(v).download("coco",location=str(root),overwrite=False)
    notes=list(root.rglob("README.roboflow.txt"))
    if not notes or not any(lic.lower() in n.read_text(errors="replace").lower() for n in notes):
        raise ValueError("Export's license does not match reviewed listing")
    # Inspect download for unexpectedly included credentials or other executable content.
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() not in DATA: raise ValueError("Unexpected export file type")
    return {"source":f"https://universe.roboflow.com/{ws}/{slug}","revision":v,"format":"COCO","license":lic,"creator":ws,"license_note":"Uploader license; original rights not independently guaranteed. Review data before training."}
def archive(root, out, key, meta):
    direct=0; nested=0; nested_files=0
    for p in root.rglob("*"):
        if p.is_symlink(): raise ValueError("Symlink in data")
        if p.is_file() and p.suffix.lower() in IMAGE: direct+=1
        if p.is_file() and p.suffix.lower()==".zip":
            s=nested_stats(p);nested+=s["images"];nested_files+=s["files"]
    if direct+nested < 1: raise ValueError("No images found in dataset")
    cat={**meta,"dataset_id":key,"images_direct":direct,"images_in_original_zips":nested,"original_zip_entries":nested_files,
         "notice":"Counts are file entries, not unique photos. Original licenses, source and attribution are preserved. Dataset contents not deduplicated."}
    (root/"SOURCE.json").write_text(json.dumps(cat,indent=2,ensure_ascii=False))
    zpath=out/(key+".zip")
    with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file(): z.write(p,p.relative_to(root))
    with zipfile.ZipFile(zpath) as z:
        if z.testzip() is not None: raise ValueError("Final zip CRC verification failed")
    whole_sha=sha(zpath); size=zpath.stat().st_size
    parts=[]
    if size>LIMIT:
        with zpath.open("rb") as f:
            i=0
            while True:
                data=f.read(8*1024**2)
                if not data: break
                outpath=out/f"{key}.zip.part{i:03d}"
                with outpath.open("wb") as dest:
                    dest.write(data); remaining=LIMIT-len(data)
                    while remaining>0:
                        chunk=f.read(min(remaining,8*1024**2))
                        if not chunk: break
                        dest.write(chunk);remaining-=len(chunk)
                parts.append(outpath);i+=1
        zpath.unlink()
    else: parts=[zpath]
    manifest={**cat,"archive_sha256":whole_sha,"archive_size":size,"assets":[{"name":p.name,"size":p.stat().st_size,"sha256":sha(p)} for p in parts]}
    (out/(key+".manifest.json")).write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print(f"{key}: verified {direct} direct and {nested} nested image entries, archive {size} bytes, {len(parts)} asset(s)")
def main():
    key=sys.argv[1]
    root=P("dataset-input")/key;out=P("dataset-output");root.mkdir(parents=True,exist_ok=True);out.mkdir(exist_ok=True)
    if key in HF: meta=hf_acquire(key,root)
    elif key in MD: meta=mendeley_acquire(key,root)
    elif key=="eur-kaa": meta=github_acquire(root)
    elif key in RF: meta=roboflow_acquire(key,root)
    else: raise ValueError("Unknown source")
    archive(root,out,key,meta)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print("Dataset acquisition stopped:",type(e).__name__, "(source/license/availability or integrity check failed; no data published)")
        sys.exit(1)
