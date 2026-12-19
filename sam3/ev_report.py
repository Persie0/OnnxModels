"""Validate experimental EV-M packs and prepare transparent release notes."""
import hashlib
import json
import math
import statistics
import zipfile
from pathlib import Path

DIST = Path('dist')
SOURCE = Path(__file__).parent

def read(path):
    return json.loads(path.read_text())

def sha(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()

def valid_rows(data, expected):
    rows = data['rows']
    assert len(rows) == expected
    assert len({(r['image'], r['prompt']) for r in rows}) == expected
    for r in rows:
        assert 0 <= r['iou'] <= 1 and math.isfinite(r['iou'])
        assert r['detections'] >= 0 and math.isfinite(r['total_s']) and r['total_s'] > 0
    return rows

lines = []
for kind in ('compact', 'full'):
    meta = read(DIST / f'sam3-{kind}-evm.json')
    assert meta['family'] == kind and meta['mode'] == 'evm'
    assert meta['archive'] == f'sam3-{kind}-evm.zip'
    archive = DIST / meta['archive']
    assert archive.stat().st_size == meta['archive_bytes']
    with archive.open('rb') as f:
        assert sha(f) == meta['archive_sha256']
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        assert len(names) == len(set(names)) and 'LICENSE' in names and 'manifest.json' in names
        for item in meta['files']:
            info = z.getinfo(item['file'])
            assert info.file_size == item['bytes']
            with z.open(info) as f:
                assert sha(f) == item['sha256']
    result = read(DIST / f'{kind}-evm-results.json')
    assert result['kind'] == kind
    rows = valid_rows(result, 8)
    reference = read(SOURCE / f'{kind}-ref.json')
    assert reference['kind'] == kind
    refs = valid_rows(reference, len(reference['rows']))[:8]
    assert refs and len(refs) <= len(rows)
    assert [(r['image'], r['prompt']) for r in rows[:len(refs)]] == [(r['image'], r['prompt']) for r in refs]
    mean = statistics.mean(r['iou'] for r in rows)
    paired = rows[:len(refs)]
    delta = statistics.mean(a['iou'] - b['iou'] for a, b in zip(paired, refs))
    changes = sum(a['detections'] != b['detections'] for a, b in zip(paired, refs))
    size = sum(f['bytes'] for f in meta['files'])
    original = sum(f['original_bytes'] for f in meta['files'])
    median = statistics.median(r['total_s'] for r in rows[1:])
    lines.append(f"| {kind.title()} | {archive.stat().st_size / 1e6:.1f} | {size / 1e6:.1f} | {original / 1e6:.1f} | {median:.2f} | {mean * 100:.2f}% | {delta * 100:+.2f} | {changes}/{len(refs)} |")
    (DIST / f'{kind}-ref.json').write_bytes((SOURCE / f'{kind}-ref.json').read_bytes())

notes = '''Built with SAM. These unofficial EV-M image-student packs are experimental; segmentation quality can differ substantially from the original models. Each ZIP contains the SAM License.

| Pack | ZIP MB | Model and support files MB | Original files MB | Median scan seconds | Mean mask IoU | Paired IoU change (points) | Paired detection count changed |
|---|---:|---:|---:|---:|---:|---:|---:|
''' + '\n'.join(lines) + '''

Mean IoU covers eight COCO128-seg photos per pack, using class-union masks at 0.50 confidence. Paired IoU change and detection count compare only the cases available in the included original reference JSON for each family; they are not eight-case comparisons. Reference measurements were made in a separate CPU run. Median scan time covers the last seven scans with four requested LiteRT threads; hardware and runtime differences prevent direct speed comparisons with the reference. These small exploratory samples do not establish general accuracy or phone performance.

SHA256SUMS covers the ZIPs, metadata, results, references and CPU details. Extract one pack and verify its manifest before integration. The app is separate from this release.
'''
Path('release.md').write_text(notes)
print(notes)
