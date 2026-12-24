"""Seed-first panel labels, computed in hidden/logit space, never probabilities."""
import numpy as np
import torch
import torch.nn.functional as F


def cache_values(cache):
    if 'hidden' in cache and 'head' in cache:
        x = torch.as_tensor(np.asarray(cache['hidden'])).float()
        head = torch.as_tensor(np.asarray(cache['head'])).float()
    elif 'logits' in cache:
        x = torch.as_tensor(np.asarray(cache['logits'])).float()
        head = None
    else:
        raise ValueError('replacement_gain requires per-body hidden states plus shared head, or raw logits; log-probability caches are insufficient')
    if 'alignment' in cache:
        x = torch.einsum('tbd,bde->tbe', x, torch.as_tensor(cache['alignment']).float())
    if 'scale' in cache:
        x = x * torch.as_tensor(cache['scale']).float()
    if 'bias' in cache:
        x = x + torch.as_tensor(cache['bias']).float()
    return x, head


def replacement_gain(cache, offsets, slots=3):
    """Return expert labels (seed excluded) for each window and greedy slot.

    Cache arrays: hidden[T,B,D] + head[V,D], or logits[T,B,V];
    targets[T]. Optional per-body alignment[B,D,D], scale[B,D], bias[B,D].
    Each candidate is compared at the same panel size with normalized positive
    body_weights[B] (uniform by default). One shared head and one CE softmax.
    """
    x, head = cache_values(cache)
    y = torch.as_tensor(np.asarray(cache['targets'])).long()
    if x.ndim != 3 or x.shape[0] != len(y) or not 0 < slots < x.shape[1]:
        raise ValueError('invalid raw cache shape or slot count')
    weights = torch.as_tensor(cache.get('body_weights', np.ones(x.shape[1]))).float()
    if weights.shape != (x.shape[1],) or not torch.all(weights > 0):
        raise ValueError('body_weights must be positive, one per body')
    labels = []
    with torch.no_grad():
        for a, b in zip(offsets[:-1], offsets[1:]):
            if b <= a:
                raise ValueError('routing windows must contain scored tokens')
            panel, chosen = [0], []
            for _ in range(slots):
                losses = []
                candidates = [i for i in range(1, x.shape[1]) if i not in panel]
                for candidate in candidates:
                    ids = panel + [candidate]
                    h = (x[a:b, ids] * weights[ids][None, :, None]).sum(1) / weights[ids].sum()
                    logits = h @ head.T if head is not None else h
                    losses.append(float(F.cross_entropy(logits, y[a:b])))
                winner = candidates[int(np.argmin(losses))]
                panel.append(winner); chosen.append(winner - 1)
            labels.append(chosen)
    return np.asarray(labels, dtype=np.int64)


def slot_scores(logits):
    """Convert slot classifier logits [...,K,C] to a distinct ranked panel."""
    z = np.asarray(logits)
    out = np.full(z.shape[:-2] + (z.shape[-1],), -1e9, np.float32)
    for slot in range(z.shape[-2]):
        masked = np.where(out > -1e9, -np.inf, z[..., slot, :])
        pick = masked.argmax(-1)
        np.put_along_axis(out, pick[..., None], z.shape[-2] - slot, axis=-1)
    return out


def window_statistics(cache, offsets, seed_weight=.9):
    """Legacy label statistics at new boundaries, with raw-space pair mixtures."""
    x, head = cache_values(cache)
    y = torch.as_tensor(np.asarray(cache['targets'])).long()
    lp, pair = [], []
    with torch.no_grad():
        for a, b in zip(offsets[:-1], offsets[1:]):
            h = x[a:b]
            logits = h @ head.T if head is not None else h
            target = y[a:b, None].expand(-1, h.shape[1]).reshape(-1)
            single = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target, reduction='none').reshape(b-a, -1)
            mixed = seed_weight * h[:, :1] + (1-seed_weight) * h[:, 1:]
            mixed_logits = mixed @ head.T if head is not None else mixed
            target = y[a:b, None].expand(-1, mixed.shape[1]).reshape(-1)
            joined = -F.cross_entropy(mixed_logits.reshape(-1, mixed_logits.shape[-1]), target, reduction='none').reshape(b-a, -1)
            lp.append(single.sum(0).numpy())
            pair.append((joined - single[:, :1]).sum(0).numpy())
    return np.asarray(lp), np.asarray(pair)
