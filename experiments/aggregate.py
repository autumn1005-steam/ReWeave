"""Report each target as one repeated-measure unit. Run after score_runs.py."""
import pandas as pd
import numpy as np
import itertools
from pathlib import Path
BASE=Path('extension/results')
DOMS=['MSRC_21C','KKI','Peking_1','DBLP_v1','deezer_ego_nets','ZINC_test']
KINDS=['ReWeave','RNN']
def read(k):
    return pd.read_csv(BASE/(k+'.csv'))
def save(k,records):
    pd.DataFrame(records).to_csv(BASE/(k+'.csv'),index=False)
def summarize():
    scores,req,times,mergers,fit=map(read,['scores','requests','times','mergers','fitting'])
    assert len(req)==4608 and len(scores)==2*6*(6*17+5)
    assert scores[["degree","clustering","spectrum"]].notna().all().all()
    assert len(times)==72 and len(fit)==12
    assert (mergers.h_scans==mergers.uniform_scans).all()
    methods=['raw','res','start','nearest','joint','point','uniform','replay']
    metrics=['degree','clustering','spectrum','degree_diag','clustering_diag','spectrum_diag']
    key=['domain','ratio','seed']
    sel=scores[scores.rule.isin(methods)].copy()
    s=sel.groupby(['kind','domain','rule'])[metrics].mean()
    c=sel[sel.domain!=DOMS[0]].groupby(['kind','rule'])[metrics].mean().reset_index()
    c['domain']='external'
    save('means',pd.concat([s.reset_index(),c],ignore_index=True)[['domain','kind','rule']+metrics])
    ref=sel[(sel.kind=='ReWeave')&(sel.rule=='res')].set_index(key)
    gaps=[];stability=[]
    for k,rule in [('RNN','res'),('RNN','raw')]+[('ReWeave',name) for name in methods if name!='res']:
        y=sel[(sel.kind==k)&(sel.rule==rule)].set_index(key)
        a=ref.loc[y.index].copy()
        if k=='RNN' and rule=='raw': a=sel[(sel.kind=='ReWeave')&(sel.rule=='raw')].set_index(key).loc[y.index]
        for metric in metrics:
            ds=(y[metric]-a[metric]).reset_index()
            for dom,d in ds.groupby('domain'):
                win=(d[metric]>1e-7).sum();loss=(d[metric]<-1e-7).sum()
                gaps.append(dict(kind=k,rule=rule,metric=metric,domain=dom,mean=d[metric].mean(),
                        sd=d[metric].std(),min=d[metric].min(),max=d[metric].max(),
                        wins=win,ties=6-win-loss,losses=loss))
            ext=ds[ds.domain!=DOMS[0]]
            means=ext.groupby('domain')[metric].mean()
            means4=[means['DBLP_v1'],means['deezer_ego_nets'],means['ZINC_test'],(means.KKI+means.Peking_1)/2]
            loo=[means.drop(j).mean() for j in means.index]
            stability.append(dict(kind=k,rule=rule,metric=metric,mean=means.mean(),
                wins=(means>1e-7).sum(),ties=(means.abs()<=1e-7).sum(),losses=(means<-1e-7).sum(),
                loo_min=min(loo),loo_max=max(loo),paired_domain_mean=np.mean(means4),
                access10=ext[ext.ratio==10].groupby('domain')[metric].mean().mean(),
                access25=ext[ext.ratio==25].groupby('domain')[metric].mean().mean()))
    save('contrasts',gaps)
    save('sensitivity',stability)
    allocation=[];cost=[];audit=[]
    for k,dom in itertools.product(KINDS,DOMS+['external']):
        def subset(df):
            return df[(df.kind==k)&((df.domain!=DOMS[0]) if dom=='external' else df.domain==dom)]
        r=subset(req);m=subset(mergers);w=subset(times)
        v=r[r.support>0];p=v[v.tri>0];g=r[r.q_request==1]
        left=g[g.q_final>1]
        assert len(m)==(g.q_guard>1).sum()
        assert (r.q_final<=r.q_guard).all() and (r.q_final==r.q_repair).all()
        assert (r.worsened==0).all()
        allocation.append(dict(kind=k,domain=dom,N=len(r),distinct=r[['domain','request_id']].drop_duplicates().shape[0],
            support=len(v),positive=len(p),improved=p.improved.sum(),all_improved=r.improved.sum(),worsened=r.worsened.sum(),
            err_raw=p.err_raw.mean(),err_final=p.err_final.mean(),all_raw=v.err_raw.mean(),all_final=v.err_final.mean(),
            connected_req=len(g),disc_raw=(g.q_raw>1).sum(),disc_guard=(g.q_guard>1).sum(),disc_final=len(left),
            impossible=((left.isolates>0)|(left.edges_short>0)).sum(),
            connected=(r.q_final==1).sum(),connected_raw=(r.q_raw==1).sum(),
            degrees_match=r.degree_match.sum(),triangles_match=r.triangle_match.sum(),
            singleton=(r.pool==1).sum(),small=r.pool.between(2,8).sum(),large=(r.pool>=9).sum(),states=r.pool.sum(),
            pool_mean=r.pool.mean(),selected_new=r.selected_new.sum(),point_diff=r.point_diff.sum(),
            req_edges=r.edges_request.mean(),out_edges=r.edges.mean(),req_tri=r.tri_request.mean(),out_tri=r.tri.mean()))
        audit.append(dict(kind=k,domain=dom,n=len(m),eligible=(m.k>0).sum(),submitted=m.k.sum(),
            slots=m.h_scans.sum(),loss_success=m.h_success.sum(),uniform_success=m.uniform_success.sum(),
            loss_only=(m.h_success>m.uniform_success).sum(),uniform_only=(m.uniform_success>m.h_success).sum(),
            both=m.h_success.dot(m.uniform_success),neither=((m.h_success+m.uniform_success)==0).sum()))
        cost.append(dict(kind=k,domain=dom,requests=len(r),rollbacks=w.rollbacks.sum(),
            **{col:w[col+'_seconds'].sum()/len(r) for col in ['initial','repair','pool','res','generation','audit']}))
    save('structure',allocation)
    save('audit_summary',audit)
    save('seconds_per_graph',cost)
    save('fit_means',fit.drop(columns=['ratio','seed']).groupby('kind').mean().reset_index())
    print('Validated counts',len(req),'generated,',len(mergers),'merger diagnostics,',len(scores),'score rows')
if __name__=='__main__':
    summarize()
