"""The trained per-token combiner of the grid (``grow.combiner2``) on the Mac: numpy for a whole sequence, MLX for one decode step.

At every scored token each member of the mixture (the seed first, then the router's experts) gets a feature vector made only of
what is known before the token is seen; a small network shared by the members turns the vectors into one score per member; the
mixture's weights are the softmax of the scores. The features, in ``combiner2.chunk_features``'s order (33 per member):

    past (12)  decayed means of the member's log-probability of the earlier scored tokens at rates 0.9, 0.98, 0.995, 1;
               the router's log-weight; the seed flag; those five minus their mean over the members; log(1 + tokens seen)
    rich (12)  the previous token's log-probability (clipped at -12) and minus the members' mean; decayed means and the previous
               value of the advantage over the seed (clipped to 4 nats) and of the share of the probability mass
    conf (9)   the member's entropy and top log-probability for THIS token and both minus the members' mean; decayed means and
               the previous value of "its most likely token was the true one"

standardised with the training statistics, clipped to 30 and rounded to float16 (as the grid stored them), then the CONTEXT:
the seed's final hidden state at the token through the whitened PCA of ``grow.hid_cache`` (64 numbers, clipped to 8, float16).

Only scored tokens move the combiner (the training text scored only assistant tokens of a chat: the assistant's words and its
closing ``<|im_end|>``); a user's turn is read by the bodies and does not touch the combiner's state.

The decode-time state: the decayed sums ``y`` (4 signals x 4 rates x M), the previous token's signals ``last`` (4 x M), the count
of scored tokens ``cnt``, the GRU's state ``gh`` (M x hidden) and the router's log-weights ``lw`` (M).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

SIGNALS = 4                     # log-probability, advantage over the seed, share of the mass, "its top token was the true one"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


class Combiner:
    def __init__(self, path, info: dict) -> None:
        from safetensors.numpy import load_file
        raw = load_file(str(path))
        self.info = info
        self.kind, self.H = info["net"], int(info["hidden"])
        self.rates = np.asarray(info["rates"], dtype=np.float64)
        self.cols = np.asarray(info["cols"], dtype=np.int64)
        self.ctx_dims = int(info.get("context") or 0)
        self.clip_adv, self.clip_last, self.tol = float(info["clip_adv"]), float(info["clip_last"]), float(info["right_tol"])
        self.fclip, self.pclip = float(info.get("feature_clip", 30.0)), float(info.get("pca_clip", 8.0))
        self.mu, self.sd = raw["stats.mu"].astype(np.float32), raw["stats.sd"].astype(np.float32)
        if self.mu.size < 33:           # a combiner fitted without conf (lp-only members, PIMIX 18): statistics of the first 24 features
            assert self.cols.size == 0 or int(self.cols.max()) < self.mu.size, (self.cols.max(), self.mu.size)
            pad = 33 - self.mu.size     # the unused tail: mean 0, sd 1 (never read: every col is below the statistics' length)
            self.mu = np.concatenate([self.mu, np.zeros(pad, np.float32)])
            self.sd = np.concatenate([self.sd, np.ones(pad, np.float32)])
        self.pmean, self.P = raw["pca.mean"].astype(np.float32), raw["pca.P"].astype(np.float32)
        self.w = {k[len("net."):]: v.astype(np.float32) for k, v in raw.items() if k.startswith("net.")}
        assert self.kind in ("gru", "mlp"), self.kind
        self.n_in = self.w["a.0.weight"].shape[1]
        assert self.n_in == len(self.cols) + self.ctx_dims, (self.n_in, len(self.cols), self.ctx_dims)
        self._mx = None

    # ── numpy: a whole sequence ────────────────────────────────────────────────────────────────────
    def context(self, h: np.ndarray) -> np.ndarray:
        """(..., d) seed hidden states -> (..., dims) float32 context, rounded through float16 as the grid stored it."""
        if not self.ctx_dims:
            return np.zeros(h.shape[:-1] + (0,), dtype=np.float32)
        c = (h.astype(np.float32) - self.pmean) @ self.P
        return np.clip(c, -self.pclip, self.pclip).astype(np.float16).astype(np.float32)

    def signals(self, lp: np.ndarray, lmax: np.ndarray, lp_right: Optional[np.ndarray] = None) -> np.ndarray:
        """(L, M) log-probabilities of the true tokens and top log-probabilities -> (L, M, 4) the signals of those tokens.
        ``lp_right``: the log-probabilities "its top token was the true one" is judged on (the grid took them from the
        confidence files, the others from float16 caches); default ``lp``."""
        lp = lp.astype(np.float64)
        lr = lp if lp_right is None else lp_right.astype(np.float64)
        adv = np.clip(lp - lp[:, :1], -self.clip_adv, self.clip_adv)
        e = np.exp(lp - lp.max(axis=1, keepdims=True))
        resp = e / e.sum(axis=1, keepdims=True)
        right = (np.abs(lmax.astype(np.float64) - lr) < self.tol).astype(np.float64)
        return np.stack([lp, adv, resp, right], axis=-1)

    def norm(self, cnt) -> np.ndarray:
        """(R,) the factor that turns the decayed sums of ``cnt`` earlier tokens into decayed means (0 when there are none)."""
        if cnt <= 0:
            return np.zeros(self.rates.size)
        r = self.rates
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(r >= 1.0, 1.0 / cnt, (1.0 - r) / (1.0 - r ** cnt))

    def raw_features(self, means: np.ndarray, last: np.ndarray, cnt: float, lw: np.ndarray, ent: np.ndarray, lmax: np.ndarray) -> np.ndarray:
        """One token: ``means`` (M, 4, R), ``last`` (M, 4), ``lw``/``ent``/``lmax`` (M,) -> (M, 33) unstandardised."""
        M = lw.size
        own = np.concatenate([means[:, 0, :], lw[:, None]], axis=1)                  # (M, R + 1)
        flag = np.zeros((M, 1))
        flag[0] = 1.0
        rel = own - own.mean(axis=0, keepdims=True)
        lpl = np.maximum(last[:, 0], -self.clip_last)[:, None]
        e, mx_ = ent[:, None].astype(np.float64), lmax[:, None].astype(np.float64)
        return np.concatenate([own, flag, rel, np.full((M, 1), math.log1p(cnt)), lpl, lpl - lpl.mean(), means[:, 1, :], last[:, 1:2], means[:, 2, :], last[:, 2:3],
                               e, mx_, e - e.mean(), mx_ - mx_.mean(), means[:, 3, :], last[:, 3:4]], axis=1)

    def inputs(self, X: np.ndarray, ctx: Optional[np.ndarray]) -> np.ndarray:
        """(..., M, 33) raw features and (..., dims) context -> (..., M, n_in) network inputs."""
        x = np.clip((X.astype(np.float32) - self.mu) / self.sd, -self.fclip, self.fclip).astype(np.float16).astype(np.float32)[..., self.cols]
        if self.ctx_dims:
            c = np.broadcast_to(ctx[..., None, :], x.shape[:-1] + (self.ctx_dims,))
            x = np.concatenate([x, c], axis=-1)
        return x

    def sequence(self, lp: np.ndarray, ent: np.ndarray, lmax: np.ndarray, lw: np.ndarray, ctx: Optional[np.ndarray], lp_right: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict]:
        """The scored tokens of one segment in order: ``lp``/``ent``/``lmax`` (L, M), the router's log-weights ``lw`` (M,),
        ``ctx`` (L, dims) -> (scores (L, M), the decode state after the L tokens)."""
        L, M = lp.shape
        R = self.rates.size
        sig = self.signals(lp, lmax, lp_right) if L else np.zeros((0, M, SIGNALS))
        y = np.zeros((M, SIGNALS, R))
        X = np.zeros((L, M, 33), dtype=np.float32)
        last = np.zeros((M, SIGNALS))
        for t in range(L):
            X[t] = self.raw_features(y * self.norm(t)[None, None, :], last, t, lw, ent[t], lmax[t])
            y = y * self.rates[None, None, :] + sig[t][..., None]
            last = sig[t]
        x = self.inputs(X, ctx)                                                       # (L, M, n_in)
        w = self.w
        e = _silu(x @ w["a.0.weight"].T + w["a.0.bias"])                              # (L, M, H)
        if self.kind == "mlp":
            z = e
            h = np.zeros((M, self.H), dtype=np.float32)
        else:
            H = self.H
            gi = e @ w["gru.weight_ih_l0"].T + w["gru.bias_ih_l0"]                    # (L, M, 3H)
            Whh, bhh = w["gru.weight_hh_l0"].T, w["gru.bias_hh_l0"]
            h = np.zeros((M, H), dtype=np.float32)
            g = np.zeros_like(e)
            for t in range(L):
                gh = h @ Whh + bhh
                r = _sigmoid(gi[t, :, :H] + gh[:, :H])
                u = _sigmoid(gi[t, :, H:2 * H] + gh[:, H:2 * H])
                n = np.tanh(gi[t, :, 2 * H:] + r * gh[:, 2 * H:])
                h = (1.0 - u) * n + u * h
                g[t] = h
            z = np.concatenate([e, g], axis=-1)
        zz = np.concatenate([z, np.broadcast_to(z.mean(axis=-2, keepdims=True), z.shape)], axis=-1)
        s = (_silu(zz @ w["b.0.weight"].T + w["b.0.bias"]) @ w["b.2.weight"].T + w["b.2.bias"])[..., 0]
        state = {"y": y.astype(np.float32), "last": last.astype(np.float32), "cnt": float(L), "gh": h.astype(np.float32), "lw": np.asarray(lw, dtype=np.float32)}
        return s, state

    def empty_state(self, lw) -> dict:
        M = len(lw)
        return {"y": np.zeros((M, SIGNALS, self.rates.size), np.float32), "last": np.zeros((M, SIGNALS), np.float32), "cnt": 0.0,
                "gh": np.zeros((M, self.H), np.float32), "lw": np.asarray(lw, dtype=np.float32)}

    # ── MLX: one decode step, inside the compiled graph ────────────────────────────────────────────
    def mx_weights(self) -> dict:
        if self._mx is None:
            import mlx.core as mx
            self._mx = {k: mx.array(v) for k, v in self.w.items()}
            self._mx.update({"mu": mx.array(self.mu), "sd": mx.array(self.sd), "pmean": mx.array(self.pmean), "P": mx.array(self.P),
                             "rates": mx.array(self.rates.astype(np.float32)), "cols": mx.array(self.cols.astype(np.int32))})
        return self._mx

    @staticmethod
    def mx_state(st: dict) -> list:
        import mlx.core as mx
        return [mx.array(st["y"]), mx.array(st["last"]), mx.array(np.float32(st["cnt"])), mx.array(st["gh"]), mx.array(st["lw"])]

    def mx_scores(self, cs: list, ent, lmax, hseed):
        """Scores (M,) of the members for the token about to be drawn, and the GRU's new state. ``cs`` = [y (M, 4, R),
        last (M, 4), cnt (), gh (M, H), lw (M,)]; ``ent``/``lmax`` (M,) float32; ``hseed`` (d,) the seed's hidden state."""
        import mlx.core as mx
        W = self.mx_weights()
        y, last, cnt, gh, lw = cs
        M = lw.shape[0]
        r = W["rates"]
        nrm = mx.where(r >= 1.0, 1.0 / mx.maximum(cnt, 1.0), (1.0 - r) / mx.maximum(1.0 - mx.power(r, cnt), 1e-30))
        means = y * mx.where(cnt > 0, nrm, 0.0)[None, None, :]                        # (M, 4, R)
        own = mx.concatenate([means[:, 0, :], lw[:, None]], axis=1)
        flag = (mx.arange(M) == 0).astype(mx.float32)[:, None]
        rel = own - own.mean(axis=0, keepdims=True)
        lpl = mx.maximum(last[:, 0], -self.clip_last)[:, None]
        e, m_ = ent[:, None], lmax[:, None]
        X = mx.concatenate([own, flag, rel, mx.broadcast_to(mx.log1p(cnt), (M, 1)), lpl, lpl - lpl.mean(), means[:, 1, :], last[:, 1:2], means[:, 2, :], last[:, 2:3],
                            e, m_, e - e.mean(), m_ - m_.mean(), means[:, 3, :], last[:, 3:4]], axis=1)
        x = mx.clip((X - W["mu"]) / W["sd"], -self.fclip, self.fclip).astype(mx.float16).astype(mx.float32)
        x = mx.take(x, W["cols"], axis=1)
        if self.ctx_dims:
            c = mx.clip((hseed.astype(mx.float32) - W["pmean"]) @ W["P"], -self.pclip, self.pclip).astype(mx.float16).astype(mx.float32)
            x = mx.concatenate([x, mx.broadcast_to(c[None], (M, self.ctx_dims))], axis=1)
        else:
            c = mx.zeros((0,), dtype=mx.float32)
        ea = x @ W["a.0.weight"].T + W["a.0.bias"]
        ea = ea * mx.sigmoid(ea)
        if self.kind == "mlp":
            z, gh2 = ea, gh
        else:
            H = self.H
            gi = ea @ W["gru.weight_ih_l0"].T + W["gru.bias_ih_l0"]
            gg = gh @ W["gru.weight_hh_l0"].T + W["gru.bias_hh_l0"]
            rr = mx.sigmoid(gi[:, :H] + gg[:, :H])
            uu = mx.sigmoid(gi[:, H:2 * H] + gg[:, H:2 * H])
            nn = mx.tanh(gi[:, 2 * H:] + rr * gg[:, 2 * H:])
            gh2 = (1.0 - uu) * nn + uu * gh
            z = mx.concatenate([ea, gh2], axis=1)
        zz = mx.concatenate([z, mx.broadcast_to(z.mean(axis=0, keepdims=True), z.shape)], axis=1)
        b0 = zz @ W["b.0.weight"].T + W["b.0.bias"]
        s = ((b0 * mx.sigmoid(b0)) @ W["b.2.weight"].T + W["b.2.bias"])[:, 0]
        return s, gh2, c

    def mx_observe(self, cs: list, gh2, lp_tok, lmax):
        """The state after the drawn token: ``lp_tok`` (M,) each member's log-probability of it, ``lmax`` (M,) their top."""
        import mlx.core as mx
        y, last, cnt, gh, lw = cs
        adv = mx.clip(lp_tok - lp_tok[0], -self.clip_adv, self.clip_adv)
        resp = mx.softmax(lp_tok, axis=0)
        right = (mx.abs(lmax - lp_tok) < self.tol).astype(mx.float32)
        sig = mx.stack([lp_tok, adv, resp, right], axis=1)                           # (M, 4)
        y2 = y * self.mx_weights()["rates"][None, None, :] + sig[:, :, None]
        return [y2, sig, cnt + 1.0, gh2, lw]
