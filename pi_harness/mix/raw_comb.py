"""Hidden-only combiner for new raw-cache fits (legacy probability bundles are unchanged)."""
import numpy as np
import torch
from torch import nn
from .gain import cache_values
from pi_harness.train.stopping import Plateau


class HiddenCombiner(nn.Module):
    input_set = 'hidden'

    def __init__(self, dim, width=64):
        super().__init__()
        self.dim, self.width = dim, width
        self.net = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hidden):
        weights = self.net(hidden / 32).squeeze(-1).softmax(-1)
        return (weights[..., None] * hidden).sum(-2)

    def checkpoint(self):
        return dict(input_set=self.input_set, dim=self.dim, width=self.width, state=self.state_dict())

    @classmethod
    def load(cls, ck):
        if ck.get('input_set') != 'hidden':
            raise ValueError('combiner checkpoint input set mismatch: expected hidden')
        net = cls(ck['dim'], ck['width'])
        net.load_state_dict(ck['state'])
        return net


def fit_and_score(fit_cache, eval_cache, fit_choice, eval_choice, fit_table, eval_table,
                  patience=5, min_delta=1e-4, epochs=8, allow_caps=False):
    """Fit on disjoint documents, stop only on validation, keep the exact best."""
    from .mrouter import document_split
    def prepare(cache, choice, table):
        if any(k in cache for k in ('alignment', 'scale', 'bias')):
            raise ValueError('hidden combiner cache must contain unaligned states; affine alignment is supported for router labels only')
        x, head = cache_values(cache)
        if head is None:
            raise ValueError('hidden-only combiner requires hidden[T,B,D] and shared head[V,D]')
        if x.ndim != 3 or x.shape[0] != len(cache['targets']):
            raise ValueError('raw hidden cache must have shape [tokens, bodies, hidden_dim]')
        if len(choice) != len(table['t_off']) - 1 or np.max(choice) + 1 >= x.shape[1]:
            raise ValueError('raw hidden cache does not cover the routed bodies/windows')
        ids = np.c_[np.zeros(len(choice), dtype=int), np.asarray(choice) + 1]
        ids = np.repeat(ids, np.diff(table['t_off']), axis=0)
        if len(ids) != len(x):
            raise ValueError('raw cache token count does not match routing windows')
        return x[torch.arange(len(x))[:, None], torch.as_tensor(ids)], head, torch.as_tensor(cache['targets']).long()
    xf, head, yf = prepare(fit_cache, fit_choice, fit_table)
    xe, he, ye = prepare(eval_cache, eval_choice, eval_table)
    if not torch.equal(head, he):
        raise ValueError('fit/eval shared heads differ')
    train, val = document_split(fit_table['seg_doc'], np.diff(fit_table['off']) > 0)
    seg = np.repeat(np.arange(len(fit_table['off']) - 1), np.diff(fit_table['off']))
    ti, vi = np.flatnonzero(np.isin(seg, train)), np.flatnonzero(np.isin(seg, val))
    net = HiddenCombiner(xf.shape[-1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    def losses(x, y, indices):
        return torch.cat([torch.nn.functional.cross_entropy(net(x[j]) @ head.T, y[j], reduction='none')
                          for j in (indices[a:a + 256] for a in range(0, len(indices), 256))])
    stopper = Plateau(patience, min_delta)
    with torch.no_grad():
        stopper.observe(float(losses(xf, yf, vi).mean()))
    best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    epoch = 0
    while True:
        order = np.random.default_rng(epoch).permutation(ti)
        for a in range(0, len(order), 256):
            opt.zero_grad()
            losses(xf, yf, order[a:a + 256]).mean().backward()
            opt.step()
        with torch.no_grad():
            loss = float(losses(xf, yf, vi).mean())
        improved, done = stopper.observe(loss)
        if improved:
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
        epoch += 1
        if done or (allow_caps and epoch >= epochs):
            break
    net.load_state_dict(best)
    with torch.no_grad():
        ev = float(losses(xe, ye, np.arange(len(xe))).mean())
    return net.checkpoint(), dict(validation_loss=stopper.best, eval_loss=ev, epochs=epoch,
                                  train_documents=np.unique(fit_table['seg_doc'][train]).tolist(),
                                  validation_documents=np.unique(fit_table['seg_doc'][val]).tolist())
