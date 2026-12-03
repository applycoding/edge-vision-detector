"""Analyse phase 15 trtexec runs (GPU-only TensorRT time), paper 01. Author: Arpan Bom. Date: 2026-12-03.
Reads raw/results/times_*.json (per-iteration trtexec export), trtexec logs, clock-power TSV and state snapshots.
Writes raw/analysis.json and raw/analysis_tables.md."""
import json, re, datetime as dt
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / 'raw' / 'results'; O = R.parent
tz = dt.timezone(dt.timedelta(hours=-7))
win = {}
for l in (R / 'launcher.log').read_text().splitlines():
    m = re.match(r'(\S+ \S+) MST (START|END) (\S+)', l)
    if m:
        t = dt.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S').replace(tzinfo=tz).timestamp()
        win.setdefault(m.group(3), {})[m.group(2)] = t
fq = []; hw = []
for l in (R / 'phase15_clockpower.tsv').read_text().splitlines():
    p = l.split('\t')
    if p[0] == 'fq': fq.append((float(p[1]), [int(x) for x in p[2].split(',')]))
    if p[0] == 'hw': hw.append((float(p[1]), int(p[2])))
stats = lambda a: {'mean': float(np.mean(a)), 'p50': float(np.percentile(a, 50)), 'p95': float(np.percentile(a, 95)),
                   'p99': float(np.percentile(a, 99)), 'max': float(np.max(a)), 'min': float(np.min(a))}
runs = []
for f in sorted(R.glob('times_rep*_*.json')):
    tag = f.stem.replace('times_', ''); rep, prec = tag.split('_')
    d = json.load(open(f))
    comp = np.array([x['computeMs'] for x in d]); lat = np.array([x['latencyMs'] for x in d])
    h2d = np.array([x['h2dMs'] for x in d]); d2h = np.array([x['d2hMs'] for x in d])
    enq = np.array([x['endEnqMs'] - x['startEnqMs'] for x in d])
    log = (R / f'trtexec_{tag}.log').read_text()
    thr = float(re.search(r'Throughput: ([\d.]+) qps', log).group(1))
    w = win[tag]; a, b = w['START'] - 1, w['END'] + 1
    fs = [v for t, v in fq if a <= t <= b]
    gpu = sorted({v[14] for v in fs}); emc = sorted({v[16] for v in fs}); cpu = sorted({c for v in fs for c in v[:14]})
    pw = [v / 1e6 for t, v in hw if a <= t <= b]
    runs.append({'tag': tag, 'repeat': int(rep[3:]), 'precision': prec, 'n': len(d), 'throughput_qps': thr,
                 'gpu_compute_ms': stats(comp), 'latency_h2d_compute_d2h_ms': stats(lat), 'h2d_ms': stats(h2d),
                 'd2h_ms': stats(d2h), 'enqueue_ms': stats(enq), 'gpu_hz_seen': gpu, 'emc_hz_seen': emc,
                 'cpu_khz_seen': cpu, 'n_fq_samples': len(fs), 'vin_w_mean': float(np.mean(pw)) if pw else None,
                 'passed': '&&&& PASSED' in log})
# state comparison: governor/min/max/online per cpu and devfreq min/max/governor
def keyfields(s):
    k = {f'cpu.{c}.{f}': v[f] for c, v in s['cpu'].items() for f in ('governor', 'min_khz', 'max_khz', 'online')}
    k.update({f'devfreq.{d}.{f}': v[f] for d, v in s['devfreq'].items() for f in ('governor', 'min_freq', 'max_freq')})
    k['nvpmodel'] = s['nvpmodel_q']; return k
bef, aft, lck = (keyfields(json.load(open(R / f'state_{x}.json'))) for x in ('before', 'after', 'locked'))
diff = {k: (bef[k], aft.get(k)) for k in bef if bef[k] != aft.get(k)}
restore_rc = re.search(r'restore_rc=(\d+)', (R / 'launcher.log').read_text()).group(1)
out = {'runs': runs, 'restore_rc': int(restore_rc), 'before_after_diff': diff,
       'n_fields_compared': len(bef), 'locked_differs_from_before': sum(bef[k] != lck.get(k) for k in bef)}
json.dump(out, open(O / 'analysis.json', 'w'), indent=1)
L = ['| Repeat | Precision | GPU compute mean ms | p50 | p95 | p99 | max | H2D+compute+D2H mean ms | p99 | Enqueue mean ms | Throughput qps | GPU MHz seen | VIN W mean |',
     '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
for r in sorted(runs, key=lambda r: (r['precision'], r['repeat'])):
    g, l = r['gpu_compute_ms'], r['latency_h2d_compute_d2h_ms']
    L.append(f"| {r['repeat']} | {r['precision'].upper()} | {g['mean']:.3f} | {g['p50']:.3f} | {g['p95']:.3f} | {g['p99']:.3f} | {g['max']:.3f} | {l['mean']:.3f} | {l['p99']:.3f} | {r['enqueue_ms']['mean']:.3f} | {r['throughput_qps']:.1f} | {','.join(str(x//1000000) for x in r['gpu_hz_seen'])} | {r['vin_w_mean']:.1f} |")
L += ['', f"restore_rc={restore_rc}; fields compared before vs after: {len(bef)}; differing: {len(diff)} {diff}; locked differs from before in {out['locked_differs_from_before']} fields"]
(O / 'analysis_tables.md').write_text('\n'.join(L) + '\n'); print('\n'.join(L))
