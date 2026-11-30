"""Normalizing-flow importance sampler on the unit hypercube.

Piecewise-linear coupling layers (Mueller et al., "Neural Importance Sampling",
the same family used by i-flow). The flow maps the integration variable x in
[0,1]^d to a uniform latent z in [0,1]^d, so q(x) = prod over layers of the
bin heights of each layer's piecewise-constant density.

Training minimises the variance of w = f/q with the gradient
    grad Var = -E_q[ (f/q)^2 grad log q ],
evaluated on samples drawn with no gradient. The integrand f is therefore
called as a black box (numpy in, numpy out) and never differentiated, so the
same code works for an external LTD integrand written in Rust or C++.
"""

import math
import time

import numpy as np
import torch
from torch import nn

torch.set_default_dtype(torch.float64)
EPS = 1e-12


class PWLinearCoupling(nn.Module):
    def __init__(self, mask, n_bins=32, hidden=64, n_hidden=2, n_context=0):
        super().__init__()
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.bool))
        self.K = n_bins
        n_in = int(self.mask.sum()) + n_context
        self.n_t = int((~self.mask).sum())
        layers, w = [], n_in
        for _ in range(n_hidden):
            layers += [nn.Linear(w, hidden), nn.ReLU()]
            w = hidden
        last = nn.Linear(w, self.n_t * n_bins)
        nn.init.zeros_(last.weight)  # start as the identity map (uniform density)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*layers, last)

    def _bins(self, cond, ctx=None):
        if ctx is not None:
            cond = torch.cat([cond, ctx], dim=1)
        logits = self.net(cond).view(-1, self.n_t, self.K)
        Q = torch.softmax(logits, dim=-1) * self.K  # bin heights; sum(Q)/K = 1
        cdf = torch.cumsum(Q / self.K, dim=-1)
        left = torch.cat([torch.zeros_like(cdf[..., :1]), cdf[..., :-1]], dim=-1)
        return Q, cdf, left

    def density_pass(self, x, ctx=None):
        """x -> z; returns z and log of this layer's density factor at x."""
        cond, xt = x[:, self.mask], x[:, ~self.mask]
        Q, _, left = self._bins(cond, ctx)
        b = torch.clamp((xt * self.K).long(), 0, self.K - 1).unsqueeze(-1)
        Qb, lb = Q.gather(-1, b).squeeze(-1), left.gather(-1, b).squeeze(-1)
        zt = lb + Qb * (xt - b.squeeze(-1) / self.K)
        z = x.clone()
        z[:, ~self.mask] = torch.clamp(zt, 0.0, 1.0 - EPS)
        return z, torch.log(Qb).sum(-1)

    def sample_pass(self, z, ctx=None):
        """z -> x (inverse of density_pass); returns x and the same log density factor."""
        cond, zt = z[:, self.mask], z[:, ~self.mask]
        Q, cdf, left = self._bins(cond, ctx)
        b = torch.clamp(torch.searchsorted(cdf, zt.unsqueeze(-1).contiguous()), 0, self.K - 1)
        Qb, lb = Q.gather(-1, b).squeeze(-1), left.gather(-1, b).squeeze(-1)
        xt = b.squeeze(-1) / self.K + (zt - lb) / Qb
        x = z.clone()
        x[:, ~self.mask] = torch.clamp(xt, 0.0, 1.0 - EPS)
        return x, torch.log(Qb).sum(-1)


def default_masks(d):
    """Alternating halves and alternating parity, so every pair of dims gets coupled."""
    idx = np.arange(d)
    if d == 1:  # nothing to couple: each layer transforms the single dim (conditioned only on context)
        return [np.array([False])] * 4
    base = [idx < d // 2, idx >= d // 2, idx % 2 == 0, idx % 2 == 1]
    return base + base  # 8 layers


class Flow(nn.Module):
    def __init__(self, d, n_bins=32, hidden=64, n_hidden=2, masks=None, n_context=0):
        super().__init__()
        self.d = d
        masks = masks if masks is not None else default_masks(d)
        self.layers = nn.ModuleList(PWLinearCoupling(m, n_bins, hidden, n_hidden, n_context) for m in masks)

    def log_q(self, x, ctx=None):
        logq = torch.zeros(x.shape[0])
        for layer in self.layers:
            x, ld = layer.density_pass(x, ctx)
            logq = logq + ld
        return logq

    @torch.no_grad()
    def sample(self, n, generator=None, ctx=None):
        """ctx: optional (n, n_context) conditioning input, e.g. a sector encoding."""
        z = torch.rand(n, self.d, generator=generator)
        logq = torch.zeros(n)
        for layer in reversed(self.layers):
            z, ld = layer.sample_pass(z, ctx)
            logq = logq + ld
        return z, logq


def weight_stats(w):
    """|w|^2 (detached, for the variance gradient), mean and relative sd per sample.
    Works for real and complex weights: for complex ones Var(w) = E|w - I|^2, so the
    same loss drives q towards |f|."""
    w2 = (w.abs() ** 2).detach()
    mean = w.mean()
    sd = torch.sqrt(((w - mean).abs() ** 2).mean())
    rel = (sd / mean.abs()).item() if mean.abs() > 0 else math.inf
    return w2, mean, rel


def fmt_est(mean):
    mean = complex(mean.item()) if hasattr(mean, "item") else complex(mean)
    return f"{mean.real:+.6f}" if mean.imag == 0 else f"{mean.real:+.6f}{mean.imag:+.6f}i"


def train_flow(f, d, epochs=300, batch=4096, lr=3e-3, seed=0, log_every=50, **flow_kw):
    """Train a flow to minimise Var(f/q). Returns the flow and a training history."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    flow = Flow(d, **flow_kw)
    opt = torch.optim.Adam(flow.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history, t0 = [], time.time()
    for ep in range(epochs):
        x, logq_s = flow.sample(batch, generator=gen)
        fx = torch.from_numpy(f(x.numpy()))
        w = fx / torch.exp(logq_s)
        w2, mean, rel_sd = weight_stats(w)
        loss = -(w2 * flow.log_q(x)).mean() / w2.mean()  # variance gradient, scale-free
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(dict(epoch=ep, estimate=fmt_est(mean), rel_sd_per_sample=rel_sd))
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            print(f"    epoch {ep:4d}  est {fmt_est(mean)}  rel sd/sample {rel_sd:8.3f}  ({time.time() - t0:5.1f}s)")
    return flow, history


@torch.no_grad()
def flow_weights(flow, f, n, chunk=65536, seed=1):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, chunk):
        x, logq = flow.sample(min(chunk, n - i), generator=gen)
        out.append(f(x.numpy()) / np.exp(logq.numpy()))
    return np.concatenate(out)
