"""Choose total active bodies from measurements of this machine and this bundle."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

class ExplicitK(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if values < 1:
            parser.error('--k must be positive')
        setattr(namespace, self.dest, values)
        namespace.k_explicit = True

def machine_id():
    parts = [platform.system(), platform.machine()]
    if platform.system() == 'Darwin':
        for key in ('hw.model', 'hw.memsize', 'machdep.cpu.brand_string'):
            p = subprocess.run(['/usr/sbin/sysctl', '-n', key], capture_output=True, text=True, timeout=5, check=True)
            parts.append(p.stdout.strip())
    else:
        parts.append(platform.node())
    return '|'.join(parts)

def bundle_id(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def select_k(table, machine, bundle, space, target=200.0, max_k=None):
    """No extrapolation, cross-device reuse, or use of head-only microbenchmarks."""
    rows = []
    for r in table.get('measurements', []):
        if (r.get('machine') != machine or r.get('bundle') != bundle or r.get('space') != space
                or r.get('scope') != 'decode_loop' or r.get('status') != 'complete'):
            continue
        k = int(r['k']); samples = r.get('tok_s_samples', [])
        if k < 1 or not samples or any(not math.isfinite(float(x)) or float(x) <= 0 for x in samples):
            continue
        # Every recorded repeat must meet the target, rather than a lucky peak.
        if min(samples) >= target and (max_k is None or k <= max_k):
            rows.append(k)
    if not rows:
        raise ValueError('no measured K meets the throughput target for this machine/bundle/mixture')
    return max(rows)

def runtime_k(args, manifest, table_path, max_k, log=print):
    if getattr(args, 'k_explicit', False):
        return int(args.k)
    path = Path(table_path).expanduser()
    if not path.is_file():
        log('K table unavailable; using existing K until this bundle is benchmarked')
        return int(args.k)
    space = 'hidden' if manifest.get('pi', {}).get('mix', {}).get('mix_space') == 'hidden' else 'probability'
    try:
        k = select_k(json.loads(path.read_text()), machine_id(), bundle_id(manifest), space, max_k=max_k)
    except ValueError:
        log('K table has no entry for this bundle; using existing K until this bundle is benchmarked')
        return int(args.k)
    log(f'measured device policy: K={k} total bodies, target=200 tok/s')
    return k
