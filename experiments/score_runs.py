"""Score completed cells only. Reference arrays are opened here, after sampling."""
import panel,metrics,guard
from run_reweave import corpus
from followup import read, ROOT, DOMAINS, SOURCE
import numpy as np
import json, os, itertools, sys, csv
from pathlib import Path
from threadpoolctl import threadpool_limits
from functools import lru_cache
from collections import OrderedDict

def write_csv(p,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',encoding='utf8',newline='') as fout:
        w=csv.DictWriter(fout,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
def unpack(bits,ns):
    a=np.unpackbits(bits,axis=1).reshape(-1,60,60).astype(bool)
    assert len(a)==len(ns)
    return [g[:n,:n] for g,n in zip(a,ns)]

@lru_cache(None)
def external(domain):
    with np.load(ROOT/'domains'/(domain+'.npz')) as f:
        return ([a[:n,:n].astype(bool) for a,n in zip(f['requests'],f['n'])],
                [a[:n,:n].astype(bool) for a,n in zip(f['reference'],f['nr'])])
@lru_cache(None)
def reference(domain,r,s):
    if domain==SOURCE:
        ids=read(panel.folder((SOURCE,r,s))/'ids.json')
        return [corpus(SOURCE)[i] for i in ids['test']]
    return external(domain)[1]
@lru_cache(None)
def summaries(domain,r,s):
    ys=reference(domain,r,s)
    return metrics.summarize(ys)

def mmd(xs,ys):
    out={}
    for x,y,metric in zip(xs,ys,('degree','clustering','spectrum')):
        kxx=metrics.kern(x,x)
        kyy=metrics.kern(y,y)
        kxy=metrics.kern(x,y).mean()
        def u(k):
            return (k.sum()-np.trace(k))/(len(k)*(len(k)-1))
        u2=u(kxx)+u(kyy)-2*kxy
        b2=kxx.mean()+kyy.mean()-2*kxy
        out[metric]=np.sqrt(max(0,u2))
        out[metric+'_diag']=np.sqrt(max(0,b2))
        out[metric+'_u2']=u2
    return out

def process(kind,r,s,domain,do_check=True):
    folder=ROOT/kind/f'{r}_{s}'
    path=folder/domain
    z=np.load(path.with_suffix('.npz'),allow_pickle=False)
    run=read(path.with_suffix('.json'))
    assert run['sha256']==panel.sha(path.with_suffix('.npz'))
    assert run['selector']==panel.sha(folder/'selector.pt')
    ns=z['n']
    raw=unpack(z['raw'],ns)
    guardeds=unpack(z['guarded'],ns)
    repairs=unpack(z['repaired'],ns)
    sizes=z['sizes']
    graphs=unpack(z['candidates'],np.repeat(ns,sizes))
    start=sizes.cumsum()-sizes
    assert len(graphs)==sizes.sum()
    ref=summaries(domain,r,s)
    req=[corpus(SOURCE)[i] for i in run['ids']] if domain==SOURCE else external(domain)[0]
    scores=[]; draws=[]; audits=[]
    common=dict(kind=kind,domain=domain,ratio=r,seed=s)
    for item in run['audit']: audits.append({**common,**item})
    timing={**common,**{k:v for k,v in run.items() if k.endswith('_seconds')},
        'rollbacks':len(run['events']),'max_residual':run['max_residual']}
    timing['generation_seconds']=sum(run[k+'_seconds'] for k in ('initial','repair','pool','res'))
    xraw=metrics.summarize(raw)
    scores.append(dict(**common,rule='raw',**mmd(xraw,ref)))
    rules=['res','start','nearest','joint','point']+['uniform'+str(i) for i in range(10)]
    ind={rule:start+z[rule] for rule in rules}
    ids=np.unique(np.concatenate(list(ind.values())))
    chosen=metrics.summarize([graphs[j] for j in ids])
    uniforms=[]
    for rule in rules:
        selected=[f[np.searchsorted(ids,ind[rule])] for f in chosen]
        results=mmd(selected,ref)
        if rule=='res' and do_check:
            other=[metrics.score(x,y,b) for x,y,b in zip(metrics.hists([graphs[j] for j in ind[rule]]),
                metrics.hists(reference(domain,r,s)),(1.,.1,1.))]
            assert np.allclose(other,[results[k] for k in ('degree','clustering','spectrum')],rtol=0,atol=1.e-7), (other,results,common)
        if rule=='res' and domain==SOURCE:
            for ext in DOMAINS:
                scores.append(dict(**{**common,'domain':ext},rule='replay',**mmd(selected,summaries(ext,r,s))))
        if rule.startswith('uniform'): uniforms.append(results)
        scores.append(dict(**common,rule=rule,**results))
    scores.append(dict(**common,rule='uniform',**{k:np.mean([v[k] for v in uniforms]) for k in uniforms[0]}))
    target=z['target']
    for i,(u,a,b,c) in enumerate(zip(req,raw,guardeds,repairs)):
        row=dict(**common,i=i,request_id=run['ids'][i],n=len(u),pool=sizes[i])
        d0,t0,q0=guard.facts(u)
        row.update(edges_request=int(d0.sum()//2),tri_request=int(t0.sum()//3),q_request=q0)
        assert q0==z['requested_q'][i] and len(u)==len(a)
        for name,g in [('raw',a),('guard',b),('repair',c),('final',graphs[ind['res'][i]])]:
            d,t,q=guard.facts(g)
            mask,error=guard.err(d,t,target[i])
            row['q_'+name]=q
            row['err_'+name]=error if mask.any() else ''
            if name=='raw':
                dra=d; tra=t
                row.update(edges=int(d.sum()//2),tri=int(t.sum()//3),support=int(mask.sum()),
                    degree_match=int(np.array_equal(np.sort(d),np.sort(d0))),triangle_match=int(t.sum()==t0.sum()),
                    isolates=int((d==0).sum()),edges_short=int(d.sum()//2<len(d)-1))
            assert np.array_equal(dra,d) and tra.sum()==t.sum()
        row.update(improved=int(row['support']>0 and row['err_final']<row['err_raw']-1.e-7),
             worsened=int(row['support']>0 and row['err_final']>row['err_raw']+1.e-7))
        row['selected_new']=int(ind['res'][i]!=start[i])
        row['point_diff']=int(ind['res'][i]!=ind['point'][i])
        draws.append(row)
    z.close()
    return scores,draws,audits,timing

def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true", help="score available settings only in extension/partial/")
    partial = ap.parse_args().partial
    if not __debug__:
        ap.error("Scoring requires Python assertions.")
    cellscores=[];requests=[];audits=[];timings=[];training=[]
    for kind,r,s in itertools.product(('ReWeave','RNN'),(10,25),(42,43,44)):
        folder=ROOT/kind/f'{r}_{s}'
        if partial and not (folder/'heads.json').exists(): continue
        fit=read(folder/'fitted.json')
        head=read(folder/'heads.json')
        assert fit['steps']==1500
        training.append(dict(kind=kind,ratio=r,seed=s,generator_seconds=fit['seconds'],
            **{k:v for k,v in head.items() if k.endswith('_seconds')}))
        for domain in [SOURCE]+DOMAINS:
            if partial and not (folder/(domain+'.json')).exists(): continue
            print(kind,r,s,domain,flush=True)
            rows,details,log,meta=process(kind,r,s,domain)
            cellscores+=rows
            requests+=details
            audits+=log
            timings.append(meta)
    if not partial:
        assert len(timings)==72 and len(requests)==4608
        assert all(x['worsened']==0 for x in requests)
    out=ROOT/('partial' if partial else 'results')
    out.mkdir(exist_ok=True)
    for k,data in [('scores',cellscores),('requests',requests),('mergers',audits),('times',timings),('fitting',training)]:
        write_csv(out/(k+'.csv'),data)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
