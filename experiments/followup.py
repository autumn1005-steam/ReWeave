"""Train matched rankers and generate six collections per fit.

Only the source training graphs and target request graphs enter generation.
Use score_runs.py to open the disjoint evaluation references separately.
"""
from pathlib import Path
import time, json, sys, os
from time import perf_counter as timer
import panel, train, guard, repair, ranking, condition_rnn
from paired_mergers import audit_merger
from run_reweave import (compute_topology_plan_v4,batch_local_closure_controls,
    local_closure_control_from_adjacency,target_transitivity_from_plan,
    batch_distributional_local_closure_controls,
    distributional_local_closure_control_from_adjacency,writefile)
from threadpoolctl import threadpool_limits
import torch
import numpy as np

ROOT=Path('extension')
SOURCE='MSRC_21C'
DOMAINS=['KKI','Peking_1','DBLP_v1','deezer_ego_nets','ZINC_test']
def read(p):
    return json.loads(p.read_text())
def record(p,obj):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False))
    os.replace(tmp,p)
def pack(gs):
    a=np.zeros((len(gs),60,60),bool)
    for i,g in enumerate(gs):
        a[i,:len(g),:len(g)]=g
    return np.packbits(a.reshape(len(gs),-1),axis=1)
def sel_fit(xs,seed,batches):
    # Same initialized network and exact same minibatch schedule as ranking.fit4.
    torch.manual_seed(seed)
    net=ranking.Residual()
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    trace=[]
    for step,ids in enumerate(batches):
        x,mask=xs[step%4]
        b=x[ids]
        w=net(b).squeeze(-1).masked_fill(~mask[ids],-torch.inf).softmax(1)
        loss=(w*b.square().mean(-1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trace.append(float(loss.detach()))
    assert len(trace)==1500 and np.isfinite(trace).all()
    assert {int(v["step"]) for v in opt.state.values()}=={1500}
    return dict(net=net.state_dict(),trace=trace,batches=batches,optimizer=opt.state_dict())

def fit_heads(c,graphs,visible):
    t=timer()
    target=np.mean([ranking.cdf(a) for a in visible],axis=0)
    xs=[ranking.tensor(ranking.choices(c,graphs,k),target) for k in range(5100,5104)]
    t1=timer()
    fitted=ranking.fit4(xs,c[2])
    t2=timer()
    other=sel_fit(xs,c[2],fitted['batches'])
    t3=timer()
    return dict(target=torch.tensor(target),res=fitted,point=other,
        pool_seconds=t1-t,fit_seconds=t2-t1,point_seconds=t3-t2)

class Observed(guard.State):
    """Read-only snapshots around the exact published operations."""
    def commit(self,stage,*args,**kwargs):
        if stage=='balance':
            self.repaired=self.graph.copy()
        ok=super().commit(stage,*args,**kwargs)
        if stage in ('dclr','postjoin'):
            self.guarded=self.graph.copy()
        return ok
repair.State=Observed

@torch.inference_mode()
def initial(kind,model,graphs,seed):
    sub=[torch.tensor(g,dtype=torch.float32) for g in graphs]
    result=[]
    if kind=="RNN":
        adj,prob=condition_rnn.draw(model,graphs,seed+9301)
    else:
        noise=torch.randn(len(sub),186,16,generator=torch.Generator().manual_seed(seed+3077))
    plans=torch.stack([compute_topology_plan_v4(x).values[0] for x in sub]).float()
    for i in range(0,len(sub),8):
        u=sub[i:i+8]
        plan=plans[i:i+8]
        dist=batch_distributional_local_closure_controls(
            [distributional_local_closure_control_from_adjacency(x) for x in u],
            dtype=plan.dtype,device='cpu')
        if kind=='ReWeave':
            z=model.posterior(plan)[0]
            local=batch_local_closure_controls(
                [local_closure_control_from_adjacency(x) for x in u],
                target_transitivity=target_transitivity_from_plan(plan),
                dtype=plan.dtype,device='cpu')
            out=model.model(plan,z,torch.tensor(list(map(len,u))),noise[i:i+8],local,dist,
                apply_local_closure_redistribution=False)
        for j,graph in enumerate(u):
            n=len(graph)
            if kind=='ReWeave':
                a=out.hard_adjacency[j,:n,:n].numpy().astype(bool)
                p=out.probabilities[j,:n,:n].numpy().astype(float)
                d=out.hard_projection.integer_degrees[j,:n].numpy()
                resid=float(out.projection.max_degree_residual.flatten()[j])
            else:
                a,p=adj[i+j],prob[i+j]
                d=a.sum(1)
                resid=None
            count=round(n*float(plan[j,14]))
            assert count==repair.cc(graphs[i+j])
            target=dist.target_histogram[j].numpy().astype(float)
            assert np.isfinite(p).all()
            result.append((a,d,target,p,count,resid))
    return result

def generate(kind,model,graphs,offset,c,template):
    t=timer()
    batch=initial(kind,model,graphs,c[2]+offset)
    t1=timer()
    assert len(batch)==64
    states=[]
    for i,(a,d,target,p,q,resid) in enumerate(batch):
        if resid is not None and resid>.002:
            raise RuntimeError(f'projection violation at {i}: {resid}')
        st=repair.decode_one(a,d,target,p,q,template,i,False,[])
        states.append(st)
        if i%16==15: print('decode',i+1,'elapsed',round(timer()-t,2),flush=True)
    t2=timer()
    return batch,states,dict(initial_seconds=t1-t,repair_seconds=t2-t1)

def coordinate(x,n):
    b=x.numpy().astype('float64')
    j=np.zeros(64,dtype=int)
    total=b[:,0].sum(0)
    for _ in range(5):
        for i in range(64):
            total-=b[i,j[i]]
            j[i]=np.square(total+b[i,:n[i]]).sum(1).argmin()
            total+=b[i,j[i]]
    return j

@torch.inference_mode()
def select(st,states,dom,r,s):
    dcode=3 if dom==SOURCE else 7+DOMAINS.index(dom)
    key=231001+7202 if dom==SOURCE else 5203
    t=timer()
    pools=[]
    for i,state in enumerate(states):
        a=state.graph.copy()
        rng=np.random.default_rng([dcode,r,s,key,i])
        try:
            pools.append(ranking.pool(a,rng))
        except (guard.InvalidGraph,AssertionError,FloatingPointError):
            state.events.append(dict(stage="pool",reason="invalid_candidate"))
            pools.append([a])
    x,mask=ranking.tensor(pools,st['target'].numpy())
    n=mask.sum(1).numpy()
    t1=timer()
    choices={}
    timers={'pool_seconds':t1-t}
    for name in ('res','point'):
        t1=timer()
        net=ranking.Residual()
        net.load_state_dict(st[name]['net'])
        choices[name]=ranking.decision(net.eval(),x,mask)
        timers[name+'_seconds']=timer()-t1
    choices['start']=np.zeros(64,dtype=int)
    choices['nearest']=x.square().sum(2).masked_fill(~mask,torch.inf).argmin(1).numpy()
    t1=timer()
    choices['joint']=coordinate(x,n)
    timers['coordinate_seconds']=timer()-t1
    rand=np.random.default_rng([dcode,r,s,key,311]).integers(0,n,size=(10,64))
    for i,j in enumerate(rand): choices['uniform'+str(i)]=j
    for i,st0 in enumerate(states):
        chosen=pools[i][choices['res'][i]]
        st0.check(st0.graph,chosen,'ranking')
    assert all(((0<=indices)&(indices<n)).all() for indices in choices.values())
    return pools,choices,timers

def evaluate(kind,model,c,dom,graphs,offset,template,out,frozen,selector_sha,raw_ids):
    _,r,s=c
    path=out/dom
    print(time.asctime(),kind,c,dom,'start',flush=True)
    batch,states,meta=generate(kind,model,graphs,offset,c,template)
    pools,choices,timing=select(frozen,states,dom,r,s)
    meta.update(timing)
    audit=[]
    t=timer()
    for i,(row,state) in enumerate(zip(batch,states)):
        a,d,target,p,q,resid=row
        if q==1 and repair.cc(state.guarded)>1:
            log=audit_merger(state.guarded,target,state.mask,[r,s,offset,i,7081])
            assert log['h_scans']==log['uniform_scans']
            audit.append(dict(i=i,**log))
    meta['audit_seconds']=timer()-t
    writefile(path.with_suffix('.npz'),n=np.array(list(map(len,graphs))),
        raw=pack([row[0] for row in batch]),target=np.stack([row[2] for row in batch]),
        requested_q=np.array([row[4] for row in batch]),
        guarded=pack([st.guarded for st in states]), repaired=pack([st.repaired for st in states]),
        candidates=pack([g for pool in pools for g in pool]),sizes=np.array(list(map(len,pools))),
        **choices)
    meta.update(domain=dom,r=r,s=s,offset=offset,kind=kind,selector=selector_sha,
       generator=frozen['generator'],events=[dict(i=i,**ev) for i,st0 in enumerate(states) for ev in st0.events],
       audit=audit,sha256=panel.sha(path.with_suffix('.npz')),ids=raw_ids,
       max_residual=max(row[5] for row in batch) if kind=='ReWeave' else None)
    record(path.with_suffix('.json'),meta)
    print(time.asctime(),dom,'complete',flush=True)


def main(kind,r,s):
    assert kind in ['RNN','ReWeave']
    c=(SOURCE,r,s)
    p,train_g,idx=panel.split(*c)
    visible=[g.astype(bool) for g in train_g]
    out=ROOT/kind/f'{r}_{s}'
    out.mkdir(parents=True,exist_ok=True)
    ids=read(p/'ids.json')
    if kind=='ReWeave':
        meta=read(p/'trained.json')
        assert panel.sha(p/'ck1500.pt')==meta['checkpoint']
        model=train.trainer(*c)
        train.restore(model,p)
        meta['seconds']=meta['finished']-(p/'config.json').stat().st_mtime
        record(out/'fitted.json',meta)
    else:
        meta=read(out/'fitted.json')
        assert panel.sha(out/'generator.pt')==meta['checkpoint']
        model=torch.load(out/'generator.pt',weights_only=True,map_location='cpu')
    assert meta['steps']==1500 and meta['ids']==panel.sha(p/'ids.json')
    template=repair.template(c)
    dest=out/'selector.pt'
    if not (out/'heads.json').exists():
        graphs=[visible[i] for i in idx]
        batch,states,timings=generate(kind,model,graphs,0,c,template)
        starts=[st.graph.copy() for st in states]
        writefile(out/'training.npz',n=np.array(list(map(len,graphs))),
                  raw=pack([row[0] for row in batch]),start=pack(starts))
        heads=fit_heads(c,starts,visible)
        heads.update(generator=meta['checkpoint'],manifest=meta['ids'])
        torch.save(heads,dest)
        timings.update({k:v for k,v in heads.items() if k.endswith('_seconds')})
        timings.update(checkpoint=panel.sha(dest),start=panel.sha(out/'training.npz'))
        record(out/'heads.json',timings)
    sha=panel.sha(dest)
    assert sha==read(out/'heads.json')['checkpoint']
    frozen=torch.load(dest,map_location='cpu',weights_only=True)
    assert frozen['generator']==meta['checkpoint'] and frozen['manifest']==meta['ids']
    for dom in [SOURCE]+DOMAINS:
        if (out/(dom+'.json')).exists():
            prev=read(out/(dom+'.json'))
            assert prev['selector']==sha and prev['sha256']==panel.sha(out/(dom+'.npz'))
            continue
        if dom==SOURCE:
            offset=231001
            j=torch.randint(len(visible),(64,),generator=torch.Generator().manual_seed(s+509+offset)).tolist()
            graphs=[visible[i] for i in j]
            raw_ids=[ids['train'][i] for i in j]
        else:
            offset=400000+1000*DOMAINS.index(dom)
            loc=ROOT/'domains'
            if not (loc/(dom+'.json')).exists():
                raise FileNotFoundError('Prepare external domains first, then rerun')
            raw_ids=read(loc/(dom+'.json'))['request_ids']
            with np.load(loc/(dom+'.npz')) as z:
                graphs=[a[:n,:n].astype(bool,copy=True) for a,n in zip(z['requests'],z['n'])]
        evaluate(kind,model,c,dom,graphs,offset,template,out,frozen,sha,raw_ids)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("generator", choices=("ReWeave", "RNN"))
    ap.add_argument("ratio", type=int, choices=(10, 25))
    ap.add_argument("seed", type=int, choices=(42, 43, 44))
    args = ap.parse_args()
    if not __debug__:
        ap.error("Matched comparisons require Python assertions.")
    with threadpool_limits(limits=1):
        main(args.generator, args.ratio, args.seed)
