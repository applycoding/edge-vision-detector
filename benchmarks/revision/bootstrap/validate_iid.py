"""Check that the i.i.d. bootstrap in block_bootstrap.py reproduces Table 23 when run with the original seed and draw order."""
import json, numpy as np
from pathlib import Path
import os
# ROUNDS_DIR: folder that holds the round folders of the data archive (rounds/)
H = Path(os.environ.get('ROUNDS_DIR', Path(__file__).resolve().parents[2]))
d=json.load(open(H/'vm_1000frame/raw/yolov8n_1000frame_one_count_per_settle.json'))
orig=json.load(open(H/'vm_1000frame/raw/analysis.json'))
rng=np.random.default_rng(20261201); B=10000
runs=sorted(d['runs'],key=lambda r:(r['repeat'],r['threads']))
bad=0
ref={(r['repeat'],r['threads']):r for r in orig['rows']}
for r in runs:
    a=np.array(r['total_ms'],float); n=len(a); p99=np.empty(B); fps=np.empty(B)
    for s in range(0,B,1000):
        x=a[rng.integers(0,n,size=(1000,n))]; p99[s:s+1000]=np.percentile(x,99,axis=1); fps[s:s+1000]=1000/x.mean(axis=1)
    mine=[float(np.percentile(p99,2.5)),float(np.percentile(p99,97.5)),float(np.percentile(fps,2.5)),float(np.percentile(fps,97.5))]
    o=ref[(r['repeat'],r['threads'])]; theirs=o['p99_ci']+o['fps_ci']
    ok=np.allclose(mine,theirs,atol=1e-9)
    bad+= (not ok)
print('runs checked',len(runs),'mismatches',bad)
