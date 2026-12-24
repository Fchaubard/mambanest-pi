"""Causal routing windows shared by cache fits and teacher-forced scoring."""
import numpy as np
from pi_harness.runtime.state_contract import StateContract


def routing_windows(table, pos, reroute_every=0, cadence='turn', contract=None):
    """Split scored positions at routing boundaries, measured in *all* tokens.

    When seg_doc is present, segment cuts do not reset the routing clock.
    t_is_start distinguishes real assistant starts from segment continuations.
    Turn starts reset the periodic clock only for turn cadence.
    """
    sc = contract if contract is not None else StateContract(cadence=cadence, reroute_every=int(reroute_every))
    pos = np.asarray(pos)
    first, offsets, segs, source = [], [], [], []
    last, doc = -1, None
    for seg in range(len(table['seg_t0']) - 1):
        current_doc = table.get('seg_doc', np.arange(len(table['seg_t0']) - 1))[seg]
        if current_doc != doc:
            last, doc = -1, current_doc
        for turn in range(table['seg_t0'][seg], table['seg_t0'][seg + 1]):
            a, b = table['t_off'][turn:turn + 2]
            for j in range(a, b):
                p = int(pos[j])
                start = j == a and bool(table.get("t_is_start", np.ones(len(table["t_seg"]), bool))[turn])
                if last < 0:
                    start = True
                if sc.route_due(p, last, start):
                    route_pos = p if start or last < 0 or not sc.reroute_every else last + sc.reroute_every
                    first.append(route_pos); offsets.append(j); segs.append(seg); source.append(turn)
                    last = route_pos
    offsets.append(len(pos))
    return dict(t_first=np.asarray(first, dtype=np.int64), t_off=np.asarray(offsets, dtype=np.int64),
                t_seg=np.asarray(segs, dtype=np.int64), source_turn=np.asarray(source, dtype=np.int64),
                seg_t0=np.r_[0, np.cumsum(np.bincount(segs, minlength=len(table['seg_t0']) - 1))])


def apply_windows(table, pos, reroute_every, cadence='turn'):
    out = dict(table)
    win = routing_windows(table, pos, reroute_every, cadence)
    source = win.pop('source_turn')
    for key in ('t_ord', 't_doc_ord', 't_is_start'):
        if key in out:
            out[key] = out[key][source]
    out.update(win)
    out['tn'] = np.diff(out['t_off'])
    out['N'] = len(out['t_first'])
    out['turn'] = np.repeat(np.arange(out['N']), out['tn'])
    return out
