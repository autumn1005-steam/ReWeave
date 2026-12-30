"""Verify that saved networks reproduce selection on all evaluation pools."""
import panel, torch, numpy as np
from threadpoolctl import threadpool_limits
import ranking, itertools
from followup import ROOT, SOURCE, DOMAINS, read, coordinate
from score_runs import unpack,write_csv
def stepcheck(st):
    assert torch.isfinite(torch.as_tensor(st['trace'])).all() and len(st['trace'])==1500
    assert {int(v['step']) for v in st['optimizer']['state'].values()}=={1500}
    assert st['batches'].shape==(1500,8)
    assert all(torch.isfinite(t).all() for t in st['net'].values())
def verify(kind,r,s):
    out=ROOT/kind/f'{r}_{s}'
    p=panel.folder((SOURCE,r,s))
    fit=read(out/'fitted.json')
    genfile=p/'ck1500.pt' if kind=='ReWeave' else out/'generator.pt'
    assert fit['checkpoint']==panel.sha(genfile)
    gen=torch.load(genfile,weights_only=True,map_location='cpu')
    if kind=='ReWeave':
        assert gen['optimizer_step']==len(gen['trace'])==1500 and len(gen['batch_sequence'])==12000
        assert {int(v['step']) for v in gen['optimizer_state']['state'].values()}=={1500}
        assert np.isfinite([row['total'] for row in gen['trace']]).all()
        assert all(torch.isfinite(t).all() for t in gen['model_state'].values())
        gpar=sum(t.numel() for t in gen['model_state'].values())
    else:
        stepcheck(gen)
        gpar=sum(t.numel() for t in gen['net'].values())
    assert panel.sha(out/'selector.pt')==read(out/'heads.json')['checkpoint']
    heads=torch.load(out/'selector.pt',weights_only=True,map_location='cpu')
    assert heads['generator']==panel.sha(genfile)
    assert heads['manifest']==fit['ids']==panel.sha(p/'ids.json')
    for j in ['res','point']:
        stepcheck(heads[j])
    assert torch.equal(heads['res']['batches'],heads['point']['batches'])
    for domain in [SOURCE]+DOMAINS:
        with np.load(out/(domain+'.npz')) as z:
            ns=z['sizes']
            gs=unpack(z['candidates'],np.repeat(z['n'],ns))
            starts=ns.cumsum()-ns
            pools=[gs[i:i+n] for i,n in zip(starts,ns)]
            x,m=ranking.tensor(pools,heads['target'].numpy())
            for name in ('res','point'):
                net=ranking.Residual()
                net.load_state_dict(heads[name]['net'])
                ids=ranking.decision(net.eval(),x,m)
                assert np.array_equal(ids,z[name]),(domain,kind,r,s,name)
            assert np.array_equal(z['nearest'],x.square().sum(2).masked_fill(~m,torch.inf).argmin(1).numpy())
            assert np.array_equal(z['joint'],coordinate(x,ns))
            assert not z['start'].any()
            code=3 if domain==SOURCE else 7+DOMAINS.index(domain)
            key=231001+7202 if domain==SOURCE else 5203
            rand=np.random.default_rng([code,r,s,key,311]).integers(0,ns,size=(10,64))
            for i in range(10): assert np.array_equal(z['uniform'+str(i)],rand[i])
    return dict(kind=kind,ratio=r,seed=s,gen_state_elements=gpar,
        ranker_parameters=sum(p.numel() for p in net.parameters()),generator_steps=1500,ranker_steps=1500,
        point_steps=1500,matched_batches=1500,evaluations=6,selections_recomputed=6*64*15)
if __name__=='__main__':
    rows=[]
    with threadpool_limits(limits=1):
        for c in itertools.product(('ReWeave','RNN'),(10,25),(42,43,44)):
            rows.append(verify(*c));print(c,'OK',flush=True)
    write_csv(ROOT/'weight_audit.csv',rows)
