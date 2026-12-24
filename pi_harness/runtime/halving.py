"""Causal successive-halving experiment, with explicit accounting for diagnostic heads.

Output is a hidden/logit mixture. Exact running per-body NLL additionally requires
2K vocabulary projections/normalizers for each of the first 64/128 generated
positions. Never describe this experiment as a one-head decode path in that phase.
"""
import time
import numpy as np

class RunningLoss:
    def __init__(self, members, k, cut):
        if cut not in (64,128) or len(members)!=2*k:raise ValueError('need 2K members and cut=64/128')
        self.members=tuple(members);self.k=k;self.cut=cut;self.n=0
        self.loss=np.zeros(len(members),dtype=np.float64)
    def observe(self, token_nll):
        x=np.asarray(token_nll,dtype=np.float64)
        if x.shape!=self.loss.shape or not np.isfinite(x).all():raise ValueError('invalid causal NLL')
        self.loss+=x;self.n+=1
        return np.argsort(self.loss,kind='stable')[:self.k] if self.n==self.cut else None

def generate(engine,k,cut,max_new=512,stop=()):
    import mlx.core as mx
    if not getattr(engine,'hidden_mix',False):raise ValueError('halving emits a hidden mixture')
    if engine.combiner is not None and getattr(engine.combiner,'stateful',False):
        raise ValueError('fixed-panel GRU needs matched 2K/K fitted gates before halving')
    engine.k=2*k;engine.reroute(True)
    running=RunningLoss(engine.members,k,cut);began=time.perf_counter()
    stats={'cut':cut,'k':k,'diagnostic_head_rows':0,'generated':0,'selected':None}
    engine.halving_stats=stats
    for _ in range(max_new):
        if running.n<cut and tuple(engine.members)!=running.members:
            raise ValueError('panel changed before halving; cannot reuse another body loss')
        token=int(engine._draw_first().item())
        if token in stop:
            yield token;break
        selected=None
        if running.n<cut:
            logits=engine.logits(engine.h)
            nll=mx.logsumexp(logits,axis=-1)-logits[:,token]
            mx.eval(nll);selected=running.observe(np.asarray(nll))
            stats['diagnostic_head_rows']+=len(running.members)
        engine._consume(token)
        if selected is not None:
            names=[running.members[int(i)] for i in selected]
            lw=engine.logw[mx.array(selected.astype(np.int32))];lw=lw-mx.logsumexp(lw)
            engine.set_members(names,lw,{'pap_halving':cut});engine.k=k
            stats['selected']=names;stats['running_nll']=(running.loss/running.n).tolist()
        stats['generated']+=1
        stats['seconds']=time.perf_counter()-began
        stats['tok_s']=stats['generated']/stats['seconds']
        yield token
