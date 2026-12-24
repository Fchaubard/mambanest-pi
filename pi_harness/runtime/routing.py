"""Shared routing boundary and bundle coverage contracts."""


def routing_due(pos, last, cadence='once', reroute_every=0, turn_start=False):
    if reroute_every < 0:
        raise ValueError('reroute_every must be nonnegative')
    return ((last < 0 and turn_start) or
            (turn_start and cadence == 'turn' and pos > last) or
            (last >= 0 and reroute_every > 0 and pos - last >= reroute_every))


def unreachable_bodies(spec, selectable):
    """Body ids not covered by a router, excluding explicitly forced-only ids."""
    return sorted(set(spec['experts']) - set(selectable) - set(spec.get('forced_only', [])))


def validate_router_coverage(spec, selectable):
    missing = unreachable_bodies(spec, selectable)
    if missing:
        raise ValueError('Router cannot select bundle bodies: ' + ', '.join(missing) +
                         '; fit these classes or explicitly list them in forced_only')


def bundle_unreachable_bodies(bundle):
    """Inspect local spec/checkpoints without loading a language model."""
    import json
    from pathlib import Path
    import torch
    root = Path(bundle)
    spec = json.loads((root / 'spec.json').read_text())
    selectable = set()
    for info in [spec['router']] + ([spec['repl']] if spec.get('repl') else []):
        ck = torch.load(root / info['file'], map_location='cpu', weights_only=False)
        kind = info.get('kind', 'mamba')
        if kind == 'tfidf':
            n = ck['state']['2.weight'].shape[0] - 1
        elif kind == 'probe':
            n = ck['state']['f.2.weight'].shape[0] - 1
        else:
            head = info['head']
            target = 'replacement_gain_0' if head == 'replacement_gain' else head
            n = next((int(c) for h, c in ck['heads'] if h == target), None)
            if n is None:
                raise ValueError('router has no head ' + head)
            n -= int(head == 'nll_seed')
        ids = list(ck.get('experts', spec['experts'][:n]))
        if len(ids) != n or ids != spec['experts'][:n]:
            raise ValueError('router class ids/order do not match bundle experts')
        selectable.update(ids)
    return unreachable_bodies(spec, selectable)
