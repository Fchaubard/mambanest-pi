"""The logit correction at decode time (PIMIX.md sections 12 and 13), in numpy: per-token weights for the four bodies AND a learned
correction of the mixed log-probabilities of the union of the bodies' most likely tokens.

The network is ``pi_harness/mix/cstudy.py: corr_net`` (spec ``corr:<d>:<r>``), trained there. Its inputs are the recurrent combiner's:
33 evidence features per body and the seed's reduced state (``soma_bptt/chat/combiner.py`` makes them, from the statistics stored with
the bundle). One decode step:

    x (M, n_in)  ->  e = SiLU(a x);  h' = GRU(e, h) per body;  z = [e, h'];  log-weights = log_softmax(b([z, mean z]))
    union U = the distinct tokens among every body's ``union`` (4) most likely; ulp (M, U) every body's log-probability of them
    delta (U,) = cand([ulp / 5, mix / 5, spread / 5, log-weights, zs(pool)]) + zp(pool) . ep(E[U]),  clipped to +-8
    the mixed distribution: log p = logsumexp(log-weights + lps); log p[U] += delta; renormalised (the rest of the vocabulary is rescaled)

``pool`` = [mean over bodies of z, max over bodies of z, the seed's context]; ``E`` = the frozen output embedding every body shares.
The state kept between tokens is the GRU's (M x d) beside the combiner's feature sums: the same bytes as the recurrent combiner."""
from __future__ import annotations

import numpy as np

PAD_LP = -30.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _lse(x, axis=0):
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class Correction:
    def __init__(self, arrays: dict, info: dict) -> None:
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
        self.info = info
        self.d = int(self.w["seq.core.weight_hh_l0"].shape[1])
        self.n_in = int(self.w["seq.a.0.weight"].shape[1])
        self.union = int(info.get("union", 4))
        self.clamp = float(info.get("clamp", 8.0))
        self._mx = None

    @classmethod
    def load(cls, path, info: dict) -> "Correction":
        try:
            from safetensors.numpy import load_file
            raw = load_file(str(path))
        except ImportError:                                           # the Mac's chat environment: MLX's own reader
            import mlx.core as mx
            raw = {k: np.array(v) for k, v in mx.load(str(path)).items()}
        return cls(raw, info)

    # ── one token ──────────────────────────────────────────────────────────────────────────────────
    def advance(self, x: np.ndarray, h: np.ndarray):
        """``x`` (M, n_in) the combiner's inputs for the token about to be drawn, ``h`` (M, d) the GRU's state ->
        (log-weights (M,), z (M, 2 d), the GRU's new state)."""
        w, d = self.w, self.d
        e = _silu(x @ w["seq.a.0.weight"].T + w["seq.a.0.bias"])
        gi = e @ w["seq.core.weight_ih_l0"].T + w["seq.core.bias_ih_l0"]
        gh = h @ w["seq.core.weight_hh_l0"].T + w["seq.core.bias_hh_l0"]
        r = _sigmoid(gi[:, :d] + gh[:, :d])
        u = _sigmoid(gi[:, d:2 * d] + gh[:, d:2 * d])
        n = np.tanh(gi[:, 2 * d:] + r * gh[:, 2 * d:])
        h2 = ((1.0 - u) * n + u * h).astype(np.float32)
        z = np.concatenate([e, h2], axis=-1)
        zz = np.concatenate([z, np.broadcast_to(z.mean(axis=0, keepdims=True), z.shape)], axis=-1)
        s = (_silu(zz @ w["seq.b.0.weight"].T + w["seq.b.0.bias"]) @ w["seq.b.2.weight"].T + w["seq.b.2.bias"])[:, 0].astype(np.float64)
        return s - _lse(s), z, h2

    def delta(self, z: np.ndarray, ctx: np.ndarray, logw: np.ndarray, ulp: np.ndarray, Eu: np.ndarray) -> np.ndarray:
        """``ulp`` (M, U) every body's log-probability of the union tokens, ``Eu`` (U, d_emb) their output-embedding rows -> delta (U,)."""
        w = self.w
        M, U = ulp.shape
        ulp = np.maximum(ulp.astype(np.float32), PAD_LP)
        pool = np.concatenate([z.mean(axis=0), z.max(axis=0), np.asarray(ctx, dtype=np.float32).reshape(-1)])
        mix_u = _lse(logw[:, None].astype(np.float32) + ulp, axis=0)
        zs = pool @ w["zs.weight"].T + w["zs.bias"]
        cf = np.concatenate([ulp.T / 5.0, mix_u[:, None] / 5.0, ((ulp.max(axis=0) - ulp.min(axis=0)) / 5.0)[:, None], np.broadcast_to(logw[None, :].astype(np.float32), (U, M)),
                             np.broadcast_to(zs[None, :], (U, zs.size))], axis=1)
        dl = (_silu(cf @ w["cand.0.weight"].T + w["cand.0.bias"]) @ w["cand.2.weight"].T + w["cand.2.bias"])[:, 0]
        dl = dl + (Eu.astype(np.float32) @ w["ep.weight"].T) @ (pool @ w["zp.weight"].T + w["zp.bias"])
        return np.clip(dl, -self.clamp, self.clamp).astype(np.float64)

    @staticmethod
    def apply(lp_mix: np.ndarray, uid: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """The corrected distribution: ``lp_mix`` (V,) the mixture's log-probabilities, ``uid`` (U,) distinct tokens, ``delta`` (U,)."""
        out = lp_mix.astype(np.float64).copy()
        grow = float((np.exp(out[uid]) * np.expm1(delta)).sum())
        out[uid] += delta
        return out - np.log1p(max(grow, -0.999999))

    # ── the state after a history of scored tokens (a body came in, or a session is read again) ────────
    def state(self, c, lp: np.ndarray, ent: np.ndarray, lmax: np.ndarray, lw: np.ndarray, ctx) -> np.ndarray:
        """The GRU's state (M, d) after the L scored tokens of a session, from the combiner ``c``'s features (``Combiner.sequence``'s)."""
        L, M = lp.shape
        R = c.rates.size
        sig = c.signals(lp, lmax) if L else np.zeros((0, M, 4))
        y, last = np.zeros((M, 4, R)), np.zeros((M, 4))
        h = np.zeros((M, self.d), dtype=np.float32)
        for t in range(L):
            X = c.raw_features(y * c.norm(t)[None, None, :], last, t, np.asarray(lw, dtype=np.float64), ent[t], lmax[t])
            x = c.inputs(X.astype(np.float32), None if ctx is None or not c.ctx_dims else ctx[t])
            _, _, h = self.advance(x, h)
            y = y * c.rates[None, None, :] + sig[t][..., None]
            last = sig[t]
        return h


class CorrCombiner:
    """``chat/combiner.py``'s combiner as the Mac engine uses it, with the correction's network in place of the combiner's own: the
    features, their statistics and the decode state [y, last, cnt, gh, lw] are the combiner's; ``gh`` is the correction's GRU state."""

    def __init__(self, comb, corr: Correction) -> None:
        assert corr.n_in == comb.n_in, (corr.n_in, comb.n_in)
        self.c, self.corr = comb, corr
        self._mxw = None

    def __getattr__(self, name):                                      # ctx_dims, context, mx_state, mx_observe, signals, ...
        return getattr(self.c, name)

    def sequence(self, lp, ent, lmax, lw, ctx, lp_right=None):
        s, st = self.c.sequence(lp, ent, lmax, lw, ctx, lp_right)
        st["gh"] = self.corr.state(self.c, np.asarray(lp), np.asarray(ent), np.asarray(lmax), lw, ctx)
        return s, st

    def empty_state(self, lw) -> dict:
        st = self.c.empty_state(lw)
        st["gh"] = np.zeros((len(lw), self.corr.d), np.float32)
        return st

    def mx_w(self) -> dict:
        if self._mxw is None:
            import mlx.core as mx
            self._mxw = {k: mx.array(v) for k, v in self.corr.w.items()}
        return self._mxw

    def mx_inputs(self, cs: list, ent, lmax, hseed):
        """The combiner's inputs (M, n_in) for the token about to be drawn and the seed's context: ``Combiner.mx_scores``'s first half."""
        import mlx.core as mx
        c_ = self.c
        W = c_.mx_weights()
        y, last, cnt, gh, lw = cs
        M = lw.shape[0]
        r = W["rates"]
        nrm = mx.where(r >= 1.0, 1.0 / mx.maximum(cnt, 1.0), (1.0 - r) / mx.maximum(1.0 - mx.power(r, cnt), 1e-30))
        means = y * mx.where(cnt > 0, nrm, 0.0)[None, None, :]
        own = mx.concatenate([means[:, 0, :], lw[:, None]], axis=1)
        flag = (mx.arange(M) == 0).astype(mx.float32)[:, None]
        rel = own - own.mean(axis=0, keepdims=True)
        lpl = mx.maximum(last[:, 0], -c_.clip_last)[:, None]
        e, m_ = ent[:, None], lmax[:, None]
        X = mx.concatenate([own, flag, rel, mx.broadcast_to(mx.log1p(cnt), (M, 1)), lpl, lpl - lpl.mean(), means[:, 1, :], last[:, 1:2], means[:, 2, :], last[:, 2:3],
                            e, m_, e - e.mean(), m_ - m_.mean(), means[:, 3, :], last[:, 3:4]], axis=1)
        x = mx.clip((X - W["mu"]) / W["sd"], -c_.fclip, c_.fclip).astype(mx.float16).astype(mx.float32)
        x = mx.take(x, W["cols"], axis=1)
        c = mx.clip((hseed.astype(mx.float32) - W["pmean"]) @ W["P"], -c_.pclip, c_.pclip).astype(mx.float16).astype(mx.float32)
        return mx.concatenate([x, mx.broadcast_to(c[None], (M, c_.ctx_dims))], axis=1), c

    def mx_advance(self, cs: list, ent, lmax, hseed):
        """(log-weights (M,), the GRU's new state, the seed's context, z (M, 2 d))."""
        import mlx.core as mx
        w, d = self.mx_w(), self.corr.d
        x, c = self.mx_inputs(cs, ent, lmax, hseed)
        gh0 = cs[3]
        e = x @ w["seq.a.0.weight"].T + w["seq.a.0.bias"]
        e = e * mx.sigmoid(e)
        gi = e @ w["seq.core.weight_ih_l0"].T + w["seq.core.bias_ih_l0"]
        gg = gh0 @ w["seq.core.weight_hh_l0"].T + w["seq.core.bias_hh_l0"]
        rr = mx.sigmoid(gi[:, :d] + gg[:, :d])
        uu = mx.sigmoid(gi[:, d:2 * d] + gg[:, d:2 * d])
        nn = mx.tanh(gi[:, 2 * d:] + rr * gg[:, 2 * d:])
        gh2 = (1.0 - uu) * nn + uu * gh0
        z = mx.concatenate([e, gh2], axis=1)
        zz = mx.concatenate([z, mx.broadcast_to(z.mean(axis=0, keepdims=True), z.shape)], axis=1)
        b0 = zz @ w["seq.b.0.weight"].T + w["seq.b.0.bias"]
        s = ((b0 * mx.sigmoid(b0)) @ w["seq.b.2.weight"].T + w["seq.b.2.bias"])[:, 0]
        return s - mx.logsumexp(s), gh2, c, z

    def mx_scores(self, cs: list, ent, lmax, hseed):                 # the engine's plain combiner path: the weights without the correction
        logw, gh2, c, _ = self.mx_advance(cs, ent, lmax, hseed)
        return logw, gh2, c

    def mx_delta(self, z, c, logw, ulp, Eu):
        """``ulp`` (M, U), ``Eu`` (U, d_emb) float32 -> delta (U,)."""
        import mlx.core as mx
        w = self.mx_w()
        M, U = ulp.shape
        ulp = mx.maximum(ulp, PAD_LP)
        pool = mx.concatenate([z.mean(axis=0), z.max(axis=0), c])
        mix_u = mx.logsumexp(logw[:, None] + ulp, axis=0)
        zs = pool @ w["zs.weight"].T + w["zs.bias"]
        cf = mx.concatenate([ulp.T / 5.0, mix_u[:, None] / 5.0, ((ulp.max(axis=0) - ulp.min(axis=0)) / 5.0)[:, None], mx.broadcast_to(logw[None, :], (U, M)),
                             mx.broadcast_to(zs[None, :], (U, zs.shape[0]))], axis=1)
        c0 = cf @ w["cand.0.weight"].T + w["cand.0.bias"]
        dl = ((c0 * mx.sigmoid(c0)) @ w["cand.2.weight"].T + w["cand.2.bias"])[:, 0]
        dl = dl + (Eu @ w["ep.weight"].T) @ (pool @ w["zp.weight"].T + w["zp.bias"])
        return mx.clip(dl, -self.corr.clamp, self.corr.clamp)


def mx_union(lp, n: int, V: int):
    """``lp`` (k, V) -> (ids (k n,) int32: every body's ``n`` most likely tokens, body-major; dup (k n,) bool: an earlier slot holds
    the same token). ``n`` passes of argmax (a sort of 200,064 values per body and token is far slower on the Mac's GPU)."""
    import mlx.core as mx
    ar = mx.arange(V)[None, :]
    work, ids = lp, []
    for i in range(n):
        a = mx.argmax(work, axis=-1)
        ids.append(a)
        if i + 1 < n:
            work = mx.where(ar == a[:, None], -mx.inf, work)
    u = mx.stack(ids, axis=1).reshape(-1).astype(mx.int32)
    m = u.shape[0]
    j = mx.arange(m)
    dup = ((u[:, None] == u[None, :]) & (j[None, :] < j[:, None])).any(axis=1)
    return u, dup


def mx_correct(lm, lp, u, dup, delta):
    """The corrected mixture: ``lm`` (V,) + ``delta`` at the union tokens (a repeated slot counts once), renormalised."""
    import mlx.core as mx
    d = mx.where(dup, 0.0, delta)
    grow = (mx.exp(mx.take(lm, u)) * mx.expm1(d)).sum()
    return lm.at[u].add(d) - mx.log1p(mx.maximum(grow, -0.999999))


def corr_engine(base):
    """``soma_bptt.chat.engine.Engine`` with the corrected draw: the two compiled functions of the combiner's path (``cfirst``,
    ``cstep``) are replaced; everything else (routing, windows, the combiner's memory) is the engine's."""
    import mlx.core as mx
    from soma_bptt.chat import engine as E

    class CorrEngine(base):
        def _fn(self, name: str):
            comb = self.combiner
            if name not in ("cfirst", "cstep") or not isinstance(comb, CorrCombiner):
                return super()._fn(name)
            s, st = self.sampler, self.stack
            sig = ("corr", name, st["k"], st["L"], st["bits"], st["n_lin"], s.temperature, s.min_p, s.top_k, s.repetition_penalty, id(comb), getattr(self, "fused", False))
            if sig in self._fns:
                return self._fns[sig]
            L, bits, n_lin, k = st["L"], st["bits"], st["n_lin"], st["k"]
            nw = len(st["flat"])
            n_top = comb.corr.union

            def advance(tok, *a):
                layers, norm_f = E.layers_of(a[:nw], L, bits, n_lin)
                flat = a[nw:]
                x = mx.broadcast_to(self.embed(tok)[None], (k, self.d))
                step = E.body_step_fused if getattr(self, "fused", False) else E.body_step          # (the fused Metal kernels of main, 2026-11-30)
                h, new = step(layers, norm_f, x, [(flat[2 * i], flat[2 * i + 1]) for i in range(L)])
                return (h, *[t for pair in new for t in pair])

            def cfirst(h, key, recent, *cs):
                lg = self.logits(h)
                lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                ent, lmax = -(mx.exp(lp) * lp).sum(-1), lp.max(-1)
                logw, gh2, c, z = comb.mx_advance(list(cs), ent, lmax, h[0])
                lm = mx.logsumexp(lp + logw[:, None], axis=0)
                u, dup = mx_union(lp, n_top, self.V)
                delta = comb.mx_delta(z, c, logw, mx.take(lp, u, axis=1), self.embed(u).astype(mx.float32))
                lm = mx_correct(lm, lp, u, dup, delta)
                tok, key2, recent2 = self._pick(lm, key, recent)
                lp_tok = mx.take(lp, tok, axis=1)
                cs2 = comb.mx_observe(list(cs), gh2, lp_tok, lmax)
                return (tok, key2, recent2, *cs2, mx.stack([lp_tok, ent, lmax]), c, logw)

            def cstep(tok, key, recent, *a):
                out = advance(tok, *a[5:])
                return (*cfirst(out[0], key, recent, *a[:5]), *out)

            fn = mx.compile({"cfirst": cfirst, "cstep": cstep}[name])
            self._fns[sig] = fn
            return fn
    return CorrEngine
