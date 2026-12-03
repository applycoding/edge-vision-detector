"""Block bootstrap re-analysis of the existing 1,000-frame rounds (analysis only, no new measurements).

Author: Arpan Bom
Date: 2026-12-02

Reads per-frame end-to-end totals (total_ms) from the raw round JSON files, read-only.
Circular block bootstrap (Politis and Romano style): for each replicate draw ceil(n/L) block start
indices uniformly from 0..n-1, take L consecutive frames from each start (wrapping around), and
truncate to n frames. L = 1 is the ordinary i.i.d. frame bootstrap used in Table 23.
Statistics per replicate: p50 and p99 (numpy percentile, linear, as in the paper) and mean FPS = 1000/mean(ms).
Also: per-sweep pick stability (p99 < 60 ms rule, highest mean FPS) with independent draws per count,
and autocorrelation diagnostics of each per-frame series.
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import os
# ROUNDS_DIR: folder that holds the round folders of the data archive (rounds/)
H = Path(os.environ.get('ROUNDS_DIR', Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent
B = 10000
STEP = 1000
LS = [1, 25, 50, 100]
SEED = 20261202
SLO = 60.0

def load_sweeps():
    sweeps = []
    d = json.load(open(H / 'vm_1000frame/raw/yolov8n_1000frame_one_count_per_settle.json'))
    for rep in (1, 2, 3):
        runs = {r['threads']: np.array(r['total_ms'], float) for r in d['runs'] if r['repeat'] == rep}
        sweeps.append(dict(round='VM 1,000 frames (5.11)', cond='1 stress worker', rep=rep, kind='threads', runs=runs))
    w = json.load(open(H / 'windows_1000frame/raw/phase8_results.json'))
    wb = json.load(open(H / 'windows_1000frame_topup/raw/phase8b_results.json'))
    allw = w['runs'] + wb['runs']
    for cond in ('A', 'B'):
        for rep in (1, 2, 3):
            runs = {r['threads']: np.array(r['total_ms'], float) for r in allw if r['condition'] == cond and r['repeat'] == rep}
            sweeps.append(dict(round='Windows 1,000 frames (5.15)', cond=cond, rep=rep, kind='threads', runs=runs))
    t = json.load(open(H / 'thor_unlocked/raw/phase9_results.json'))
    for cond in ('A', 'B'):
        for rep in (1, 2, 3):
            runs = {r['threads']: np.array(r['total_ms'], float) for r in t['runs'] if r['condition'] == cond and r['repeat'] == rep}
            sweeps.append(dict(round='Thor CPU 1,000 frames (5.13)', cond=cond, rep=rep, kind='threads', runs=runs))
    g = json.load(open(H / 'thor_unlocked/tensorrt_gpu/raw/phase9_trt_results.json'))
    for cond in ('A', 'B'):
        for rep in (1, 2, 3):
            runs = {r['precision']: np.array(r['total_ms'], float) for r in g['runs'] if r['condition'] == cond and r['repeat'] == rep}
            sweeps.append(dict(round='Thor TensorRT 1,000 frames (5.14)', cond=cond, rep=rep, kind='precision', runs=runs))
    return sweeps

def boot_stats(a, L, rng):
    n = len(a)
    nb = -(-n // L)
    p50 = np.empty(B); p99 = np.empty(B); fps = np.empty(B)
    off = np.arange(L)
    for s in range(0, B, STEP):
        st = rng.integers(0, n, size=(STEP, nb))
        idx = ((st[:, :, None] + off[None, None, :]) % n).reshape(STEP, nb * L)[:, :n]
        x = a[idx]
        p50[s:s + STEP] = np.percentile(x, 50, axis=1)
        p99[s:s + STEP] = np.percentile(x, 99, axis=1)
        fps[s:s + STEP] = 1000.0 / x.mean(axis=1)
    return p50, p99, fps

def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def acf(a, lags):
    x = a - a.mean(); den = float((x * x).sum())
    return {int(k): float((x[:-k] * x[k:]).sum() / den) for k in lags}

def neff_mean(a, maxlag=200):
    x = a - a.mean(); n = len(a); den = float((x * x).sum()); s = 0.0
    for k in range(1, maxlag + 1):
        r = float((x[:-k] * x[k:]).sum() / den)
        if r < 0: break
        s += r
    return n / (1 + 2 * s)

def do_sweep(args):
    si, sw = args
    res = dict(round=sw['round'], cond=sw['cond'], rep=sw['rep'], kind=sw['kind'], counts={}, picks={})
    stats = {L: {} for L in LS}
    for ci_, (c, a0) in enumerate(sorted(sw['runs'].items(), key=lambda kv: str(kv[0]) if sw['kind'] == 'precision' else kv[0])):
        a = a0
        row = dict(n=len(a), mean=float(a.mean()), fps=1000 / float(a.mean()), p50=float(np.percentile(a, 50)),
                   p99=float(np.percentile(a, 99)), max=float(a.max()), over60=int((a > SLO).sum()),
                   acf=acf(a, [1, 2, 5, 10, 50, 500]), neff=neff_mean(a), boot={})
        for L in LS:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, si, ci_, L]))
            p50, p99, fps = boot_stats(a, L, rng)
            stats[L][c] = (p99, fps)
            row['boot'][L] = dict(p50_ci=ci(p50), p99_ci=ci(p99), fps_ci=ci(fps),
                                  p99_ci_width=float(ci(p99)[1] - ci(p99)[0]), fps_ci_width=float(ci(fps)[1] - ci(fps)[0]),
                                  p_p99_lt_60=float((p99 < SLO).mean()))
        res['counts'][str(c)] = row
    keys = list(stats[LS[0]].keys())
    for L in LS:
        P99 = np.stack([stats[L][c][0] for c in keys]); FPS = np.stack([stats[L][c][1] for c in keys])
        ok = P99 < SLO
        f2 = np.where(ok, FPS, -np.inf)
        rule = f2.argmax(axis=0); none = ~ok.any(axis=0)
        mean_pick = FPS.argmax(axis=0)
        dist = {str(k): float(((rule == i) & ~none).mean()) for i, k in enumerate(keys)}
        res['picks'][L] = dict(rule_pick_prob=dist, p_no_count_meets_60=float(none.mean()),
                               p_rule_equals_meanfps_pick=float(((rule == mean_pick) | none).mean()),
                               meanfps_pick_prob={str(k): float((mean_pick == i).mean()) for i, k in enumerate(keys)})
    return res

if __name__ == '__main__':
    sweeps = load_sweeps()
    # Windows B rep 3, thread 1 holds one stalled frame (35,613,463.63 ms). Analyse as recorded, and a second variant with that frame dropped.
    extra = []
    for sw in list(sweeps):
        if sw['round'].startswith('Windows') and sw['cond'] == 'B' and sw['rep'] == 3:
            runs = dict(sw['runs']); a = runs[1]; k = int(a.argmax())
            runs[1] = np.delete(a, k)
            extra.append(dict(round='Windows 1,000 frames (5.15), stalled frame dropped', cond='B', rep=3, kind='threads', runs=runs))
    allsw = sweeps + extra
    t0 = time.time()
    with Pool(4) as p:
        out = p.map(do_sweep, list(enumerate(allsw)), chunksize=1)
    json.dump(dict(B=B, L=LS, seed=SEED, slo=SLO, sweeps=out), open(OUT / 'block_bootstrap_results.json', 'w'), indent=1)
    print('done', len(out), 'sweeps in', round(time.time() - t0), 's')
