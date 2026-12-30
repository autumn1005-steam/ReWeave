"""Fit the matched recurrent control using the same source folds."""
import panel, torch, json, sys
from pathlib import Path
from condition_rnn import fit
from threadpoolctl import threadpool_limits
def run(r,s):
    c=('MSRC_21C',r,s)
    p, train, _=panel.split(*c)
    out=Path(f'extension/RNN/{r}_{s}')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'fitted.json').exists():
        assert panel.sha(out/'generator.pt')==json.loads((out/'fitted.json').read_text())['checkpoint']
        return
    with threadpool_limits(limits=1):
        st=fit([g.astype(bool) for g in train],s)
    assert st['steps']==st['optimizer_step']==1500 and torch.isfinite(st['trace']).all()
    torch.save(st,out/'generator.pt')
    meta=dict(steps=1500,seconds=st['train_time'],checkpoint=panel.sha(out/'generator.pt'),ids=panel.sha(p/'ids.json'),loss=st['trace'][-1].item())
    (out/'fitted.json').write_text(json.dumps(meta))
    print(r,s,meta,flush=True)

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed", type=int, choices=(42, 43, 44))
    ap.add_argument("--ratio", type=int, choices=(10, 25), help="default: both fractions")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Training requires Python assertions.")
    for ratio in ([args.ratio] if args.ratio else (10, 25)):
        run(ratio, args.seed)
