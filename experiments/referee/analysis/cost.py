"""Accuracy against model passes on saved GSM8K answers (CPU, exploratory).

Run: python /home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/cost.py
Rows hold [answer, gold, harness exact match]. A run costs 64 passes and fusion 128.
"""
import json,sys
sys.path.insert(0,'/home/juan.guevara/naruto/dllm-linear-probe/scripts/referee')
from referee import settle
R=json.load(open('/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/gsm8k_harness.json'))
W={k:(128 if k[0]=='F' else 64) for k in R}; n=1319
print('singles (harness %, numeric %)',{k:(round(100*sum(v[2] for v in r.values())/n,1),round(100*sum(v[0] is not None and v[0]==v[1] for v in r.values())/n,1)) for k,r in R.items()})
print('cascade | harness% | numeric% | mean passes | sequential rounds, L and D in parallel, fusion models in parallel')
for o in ('L D','L D FL','L D FD','L D L16','L D FL L16','L D L16 FL','L D L16 FD','L D FL L16 FD','L D L16 FD FL','L L16 L256','L L16 L256 L256p','L D B16','L D B16 L16','L D B16 L16 FD'):
    o=o.split(); h=u=c=s=0
    for d in R['L']:
        i,used=settle([R[k][d][0] for k in o]); r=R[o[i]][d]
        h+=r[2]; u+=r[0] is not None and r[0]==r[1]; c+=sum(W[k] for k in o[:used]); s+=64*(used-1 if 'D'==o[1] else used)
    print(f"{'+'.join(o):18} {100*h/n:5.1f} {100*u/n:5.1f}  {c/n:6.1f} {s/n:6.1f}")
