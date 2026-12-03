import json,numpy as np
from collections import defaultdict
R=json.load(open('block_bootstrap_results.json'))
LS=[str(x) for x in R['L']]
def isdrop(s): return 'dropped' in s['round']
rounds=['VM 1,000 frames (5.11)','Windows 1,000 frames (5.15)','Thor CPU 1,000 frames (5.13)','Thor TensorRT 1,000 frames (5.14)']
out=[]
P=lambda *a: out.append(' '.join(str(x) for x in a))
# 1. autocorrelation
P('## A. Autocorrelation of the per-frame totals (all counts, excluding the one stalled Windows count)\n')
P('| Round | counts | lag-1 median (min to max) | lag-10 median | lag-50 median | lag-500 median (same image, second pass) | effective n of the mean, median (min to max), of 1,000 |')
P('|---|---|---|---|---|---|---|')
for rd in rounds:
    v=[]
    for s in R['sweeps']:
        if s['round']!=rd: continue
        for c,r in s['counts'].items():
            if rd.startswith('Windows') and s['cond']=='B' and s['rep']==3 and c=='1': continue
            v.append((r['acf']['1'],r['acf']['10'],r['acf']['50'],r['acf']['500'],r['neff']))
    a=np.array(v)
    P('| %s | %d | %.2f (%.2f to %.2f) | %.2f | %.2f | %.2f | %.0f (%.0f to %.0f) |'%(rd,len(v),np.median(a[:,0]),a[:,0].min(),a[:,0].max(),np.median(a[:,1]),np.median(a[:,2]),np.median(a[:,3]),np.median(a[:,4]),a[:,4].min(),a[:,4].max()))
# 2. CI widths
P('\n## B. Confidence interval width relative to the i.i.d. bootstrap (median over counts of block width / i.i.d. width)\n')
P('| Round | Statistic | L=25 | L=50 | L=100 |')
P('|---|---|---|---|---|')
for rd in rounds:
    for stat,key in (('Mean FPS','fps_ci_width'),('p99','p99_ci_width')):
        row=[]
        for L in ('25','50','100'):
            rat=[]
            for s in R['sweeps']:
                if s['round']!=rd: continue
                for c,r in s['counts'].items():
                    if rd.startswith('Windows') and s['cond']=='B' and s['rep']==3 and c=='1': continue
                    rat.append(r['boot'][L][key]/r['boot']['1'][key])
            row.append('%.2f (%.2f to %.2f)'%(np.median(rat),min(rat),max(rat)))
        P('| %s | %s | %s |'%(rd,stat,' | '.join(row)))
# 3. pick stability
P('\n## C. Pick stability under resampling (independent draws per count, B = 10,000; rule: p99 below 60 ms, then highest mean FPS)\n')
P('For each sweep: the reported pick, then the probability that the same pick is made in a resample, under the i.i.d. bootstrap (L=1) and the block bootstrap (L=50). "none" is the probability that no count met the 60 ms budget.\n')
P('| Round | Cond | Rep | Reported pick | P(same pick), L=1 | P(same pick), L=50 | Most likely pick, L=50 (prob) | P(no count under 60 ms), L=50 | P(rule pick = highest-mean-FPS count), L=50 |')
P('|---|---|---|---|---|---|---|---|---|')
tot=defaultdict(list)
for s in R['sweeps']:
    if s['round'] not in rounds and not isdrop(s): continue
    counts=s['counts']; keys=list(counts.keys())
    ok=[k for k in keys if counts[k]['p99']<60]
    if not ok: rp=None
    else: rp=max(ok,key=lambda k:counts[k]['fps'])
    p1=s['picks']['1']['rule_pick_prob']; p50=s['picks']['50']['rule_pick_prob']
    same1=p1.get(rp,0.0) if rp else s['picks']['1']['p_no_count_meets_60']
    same50=p50.get(rp,0.0) if rp else s['picks']['50']['p_no_count_meets_60']
    mp=max(p50,key=p50.get)
    P('| %s | %s | %d | %s | %.2f | %.2f | %s (%.2f) | %.2f | %.2f |'%(s['round'],s['cond'],s['rep'],rp or 'none',same1,same50,mp,p50[mp],s['picks']['50']['p_no_count_meets_60'],s['picks']['50']['p_rule_equals_meanfps_pick']))
    if not isdrop(s): tot[s['round']].append((same1,same50))
P('\nMean over sweeps of P(same pick): ')
for rd in rounds: 
    a=np.array(tot[rd]); P('- %s: L=1 %.2f, L=50 %.2f (n=%d sweeps; lowest L=50 value %.2f)'%(rd,a[:,0].mean(),a[:,1].mean(),len(a),a[:,1].min()))
allp=np.array([x for rd in rounds for x in tot[rd]]); P('- all %d sweeps: L=1 %.2f, L=50 %.2f'%(len(allp),allp[:,0].mean(),allp[:,1].mean()))
open('bootstrap_summary_tables.md','w').write('\n'.join(out)+'\n')
print('\n'.join(out))
