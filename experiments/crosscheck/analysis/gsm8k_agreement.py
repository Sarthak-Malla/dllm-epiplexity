"""Agreement and voting on saved GSM8K answers (CPU, exploratory).

Run: python /home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/analysis/gsm8k_agreement.py
"""
import sys,json,glob
from math import comb
sys.path.insert(0,'/home/juan.guevara/naruto/dllm-crosscheck/scripts/crosscheck')
from candidates import number
def p(b,c): return min(1,2*sum(comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c)) if b+c else 1
B='/home/juan.guevara/naruto/dllm-epiplexity/.logs/'
def run(j):
    A,G={},{}
    for l in open(glob.glob(f'{B}*-{j}/samples_*.jsonl')[0]):
        r=json.loads(l); g=r['filtered_resps'][0]; g=g[0] if isinstance(g,list) else g
        A[r['doc_id']]=number(g); G[r['doc_id']]=number(r['target'].split('####')[-1])
    return A,G
N={'L':437570,'D':437571,'FL':446637,'FD':446636,'U_L':460780,'U_D':458911}
R={};G={}
for k,j in N.items(): R[k],G=run(j)
ok=lambda P:{d:P[d] is not None and P[d]==G[d] for d in G}
ref=ok(R['L'])
def show(n,P):
    c=ok(P);b=sum(c[d]and not ref[d] for d in G);k=sum(ref[d] and not c[d] for d in G)
    print(f'{n:44}{sum(c.values())}  {sum(c.values())/len(G):.3f}  vs LLaDA +{b}/-{k} p={p(b,k):.2g}')
for k in R: show(k,R[k])
def vote(ks,fb):
    o={}
    for d in G:
        v=[R[k][d] for k in ks if R[k][d] is not None]; m=max(v,key=v.count) if v else None
        o[d]=m if m is not None and v.count(m)>1 else R[fb][d]
    return o

import re
S='/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/'
def ext(p):
    f=glob.glob(S+p+'/**/samples_gsm8k*.jsonl',recursive=True); assert len(f)==1,(p,len(f)); A={}
    for l in open(f[0]):
        r=json.loads(l)
        if 'strict' in str(r.get('filter','')): continue
        g=r['filtered_resps'][0]; g=g[0] if isinstance(g,list) else g; A[r['doc_id']]=number(g)
        assert number(r['target'].split('####')[-1])==G[r['doc_id']]
    assert len(A)==1319; return A
R['A16']=ext('gsm8k-block16/gsm8k/a/run-490524'); R['A256']=ext('main-full-gsm8k/prompt_a'); R['A256p']=ext('main-full-gsm8k/prompt_b')
R['B16']=ext('gsm8k-block16/gsm8k/b/run-490525'); R['FAB']=ext('gsm8k-block16/gsm8k/fusion/run-490526')

print('L==A16 same answer on',sum(R['L'][d]==R['A16'][d] for d in G))
def cmp(n,P,m,Q):
    a,b=ok(P),ok(Q); x=sum(a[d] and not b[d] for d in G); y=sum(b[d] and not a[d] for d in G); print(f'   {n} minus {m}: +{x}/-{y} p={p(x,y):.2g}')

for a,b in (('L','D'),('A16','D'),('L','A16'),('L','A256'),('A16','A256'),('A256','A256p'),('L','B16'),('A16','B16')):
    g=[d for d in G if R[a][d] is not None and R[a][d]==R[b][d]]; k=sum(R[a][d]==G[d] for d in g); print(f'agree {a},{b}: {len(g)} questions, {k} right = {k/len(g):.3f}, wrong together {len(g)-k}')
def seq(ks,fb):
    o={};c=0
    for d in G:
        seen=[];pick=None
        for k in ks:
            c+=1; v=R[k][d]
            if v is not None and v in seen: pick=v;break
            seen.append(v)
        o[d]=pick if pick is not None else R[fb][d]
    return o,c/len(G)
S1,c1=seq(['L','D','FD'],'L');S2,c2=seq(['L','A16','A256'],'L');S3,c3=seq(['L','D','A16'],'L');S4,c4=seq(['L','D','A16','FD'],'L');S5,c5=seq(['L','A16','A256','A256p'],'L')
for n,P,c in (('L,D,FD',S1,c1),('L,A16,A256 (LLaDA only)',S2,c2),('L,D,A16',S3,c3),('L,D,A16,FD',S4,c4),('L,A16,A256,A256p (LLaDA only)',S5,c5)): show(f'stop at repeat {n} runs/q {c:.2f}',P)
cmp('L,D,A16',S3,'L,A16,A256',S2); cmp('L,D,A16,FD',S4,'L,A16,A256,A256p',S5)
