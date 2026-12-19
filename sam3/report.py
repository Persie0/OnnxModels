"""Generate release notes only after comparing real image results and file hashes."""
import hashlib, json, statistics, zipfile
from pathlib import Path
dist=Path('dist')
source=Path(__file__).parent
rows=[]
def read(path):
    return json.loads(path.read_text())
def cases(data):
    return [(x['image'],x['prompt']) for x in data]
for kind in ['compact','full']:
    ref=read(source/(kind+'-ref.json'))['rows']
    native=read(dist/(kind+'-native-results.json'))['rows']
    assert len(ref)>=(2 if kind=="compact" else 6)
    assert len(native)==6 and cases(native)[:len(ref)]==cases(ref)[:len(native)]
    for a,b in zip(native,ref):
        assert abs(a['iou']-b['iou'])<.015 and a['detections']==b['detections'],(a,b)
    for mode in (['native','balanced','fast'] if kind=='full' else ['native','fast']):
        meta=read(dist/f'sam3-{kind}-{mode}.json')
        path=dist/meta['archive']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==meta['archive_sha256']
        with zipfile.ZipFile(path) as z:
            assert 'LICENSE' in z.namelist()
            for item in meta['files']:
                with z.open(item['file']) as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==item['sha256']
        data=read(dist/f'{kind}-{mode}-results.json')['rows']
        assert cases(data)==cases(native)
        iou=statistics.mean(r['iou'] for r in data)
        delta=iou-statistics.mean(r['iou'] for r in native)
        assert iou>.15 and any(r['detections'] for r in data), (kind,mode,iou)
        if (mode=='balanced' and delta<-.05) or (mode=='fast' and delta<-.25):
            rows.append(f"| {kind.title()} {mode.title()} (withheld) | — | — | — | — | {100*iou:.2f}% | {100*delta:+.2f} | — |")
            path.unlink()
            continue
        ms=statistics.median(r['total_s'] for r in data[1:])
        count=sum(r['detections']!=b['detections'] for r,b in zip(data,native))
        size=sum(f['bytes'] for f in meta['files'])
        orig=sum(f['original_bytes'] for f in meta['files'])
        rows.append(f"| {kind.title()} {mode.title()} | {path.stat().st_size/1e6:.1f} | {size/1e6:.1f} | {100*(1-size/orig):.1f}% | {ms:.2f} | {100*iou:.2f}% | {100*delta:+.2f} | {count}/6 |")
    (dist/(kind+'-ref.json')).write_bytes((source/(kind+'-ref.json')).read_bytes())
notes="""Built with SAM. Unofficial LiteRT packs for image segmentation. The SAM License is in each ZIP.

**Start with Native** for the original resolution and weight values. Full Balanced retains resolution and uses 8-bit storage for dense matrices. Fast uses a 672px vision trunk with the original 1008px input and 288px masks. Full Fast also uses 8-bit matrix weights. Fast may miss small or crowded objects. All preserve free-form prompts.

| Pack | ZIP MB | Files MB | File savings | Median s | Mask IoU | Δ points vs Native | Count changed |
|---|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

Six COCO128-seg photos per pack. Mean class-union IoU against labels at 0.50 confidence, before app postprocessing. Count changed compares each version to Native in its family. Median seconds cover the last five CPU scans with four requested LiteRT threads. Runners may differ. These figures are exploratory and do not establish phone speed or general accuracy.

Original reference JSONs are from a separate Linux CPU run. The build compares Native to the available original cases for each family. See the accompanying results and CPU details. SHA256SUMS covers all ZIPs, metadata and results.

Extract one ZIP, verify its manifest and use the same family loader as before. Update download URLs and file hashes when integrating. The app is separate from this release.
"""
Path('release.md').write_text(notes)
print(notes)
