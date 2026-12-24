"""Phase C: jointly learn router scores and hidden mixture weights with frozen bodies.

SOMA-Research/paper/mambanest.tex, Training, line 154: 'then the mixture is
trained end to end with the top-4 assemblies'. The paper does not specify a
selection gradient. Here the forward selection is exact top-K and its backward
surrogate is a temperature-controlled softmax over top-2K plus random candidates.
Full frozen-body hidden states (not target-only LP caches) are required.
"""
import torch
from torch import nn
from torch.nn import functional as F

class JointMixture(nn.Module):
    def __init__(self, router, width, k=4, temperature=1.0):
        super().__init__()
        if k < 1 or temperature <= 0:raise ValueError('invalid K/temperature')
        self.router=router
        self.gate=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,1))
        self.k=k;self.temperature=temperature

    def scores(self, context):
        # Caller supplies a context-only router; no target ids enter this path.
        return self.router(context)

    def candidates(self, scores, generator=None):
        """The paper's top-8 + 8 random at K4; unique ids, for every library row."""
        n=scores.shape[-1];n_top=min(2*self.k,n)
        top=scores.detach().topk(n_top,-1).indices
        noise=torch.rand(scores.shape,device=scores.device,generator=generator)
        noise.scatter_(-1,top,-1)
        random=noise.topk(min(2*self.k,n-n_top),-1).indices
        return torch.cat((top,random),-1)

    def forward(self, scores, ids, hidden):
        """hidden [B,T,C,D] is evaluated with no_grad on frozen bodies.
        Routing stays fixed for this segment; weights can change per token.
        """
        if hidden.requires_grad:raise ValueError('body hidden states must be frozen')
        if ids.shape != (hidden.shape[0],hidden.shape[2]):raise ValueError('candidate shape')
        if ids.shape[1]<self.k:raise ValueError('too few candidates')
        if any(len(torch.unique(row))!=len(row) for row in ids):raise ValueError('duplicate candidate')
        chosen=scores.gather(-1,ids)
        global_top=scores.topk(self.k,-1).indices
        if not (global_top[:,:,None]==ids[:,None,:]).any(-1).all():
            raise ValueError('candidate dump omits current router top-K; regenerate frozen-body features')
        panel=chosen.topk(self.k,-1).indices
        mask=torch.zeros_like(chosen).scatter_(-1,panel,1).bool()
        gate=self.gate(hidden.float()/32).squeeze(-1)
        combined=chosen[:,None,:]+gate
        soft=F.softmax(combined/self.temperature,-1)
        hard=F.softmax(combined.masked_fill(~mask[:,None,:],-torch.inf),-1)
        weights=hard.detach()+soft-soft.detach() if self.training else hard
        return (weights[...,None]*hidden.float()).sum(-2),weights

    @staticmethod
    def loss(fused, head, targets, assistant_mask):
        if head.requires_grad:raise ValueError('shared head must be frozen')
        if not assistant_mask.any():raise ValueError('no assistant targets')
        # One vocabulary projection and one normalizer; no per-expert head pass.
        return F.cross_entropy(fused[assistant_mask] @ head.T,targets[assistant_mask])


def fit_to_plateau(model, train_epoch, validate, optimizer, save_best, patience=5, min_delta=1e-4):
    """Callbacks must use S37's hash-verified corrected fit/validation manifest.
    train_epoch refreshes candidate hidden states after router updates.
    Validation is exact top-K, never the relaxation; no step/epoch/time cap.
    """
    from pi_harness.train.stopping import Plateau
    stopper=Plateau(patience,min_delta);epoch=0
    while True:
        model.eval()
        with torch.no_grad():value=float(validate(model))
        improved,stop=stopper.observe(value)
        if improved:save_best(model,epoch,value)
        print(f'PHASE_C epoch={epoch} validation={value:.9f} plateau={stop}',flush=True)
        if stop:return value
        model.train();train_epoch(model,optimizer);epoch+=1
