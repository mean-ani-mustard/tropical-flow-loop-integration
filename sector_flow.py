"""Sector-aware hybrid: tropical sectors as explicit channels plus a conditional flow.

The plain hybrid (trop+flow) squeezes the discrete sector choice of tropical
sampling into continuous cube variables, which makes the pulled-back integrand
jump at sector boundaries. Here the sector is kept discrete:

    sigma ~ P(sigma)                       learnable categorical over all n! orderings,
                                           initialised to the tropical probabilities
    rho   ~ q_flow(rho | sigma)            flow on [0,1]^(n-1), conditioned on sigma
    a     = A_sigma(rho)                   a_{sigma_0} = 1,
                                           a_{sigma_k} = a_{sigma_(k-1)} rho_k^(1/omega_k)

Under the tropical density, sigma has probability P_trop(sigma) and rho is
uniform, and A_sigma is smooth inside each sector. The weight is

    w = [f / p_trop](a) * P_trop(sigma) / (P(sigma) q_flow(rho | sigma)),

so at initialisation (identity flow, P = P_trop) it is exactly tropical sampling.
Training minimises Var(w) with the same black-box, score-function gradient as
flow.py, now also flowing into the sector logits.
"""

import math
import time
from itertools import permutations

import numpy as np
import torch
from torch import nn

from flow import Flow

torch.set_default_dtype(torch.float64)


class SectorTable:
    """All orderings of the edges, with tropical probabilities and exponents."""

    def __init__(self, ts):
        self.ts, n = ts, ts.n
        perms = np.array(list(permutations(range(n))))
        P = np.ones(len(perms))
        omega = np.empty((len(perms), n - 1))
        for i, perm in enumerate(perms):
            B = ts.full
            for k, e in enumerate(perm):
                cand = [c for c in range(n) if B >> c & 1]
                P[i] *= ts.J[B & ~(1 << e)] / sum(ts.J[B & ~(1 << c)] for c in cand)
                if k > 0:
                    omega[i, k - 1] = ts.omega[B]
                B &= ~(1 << e)
        assert abs(P.sum() - 1) < 1e-12
        self.perms, self.P_trop, self.omega = perms, P, omega
        self.context = np.zeros((len(perms), n * n))  # flattened permutation matrices
        for i, perm in enumerate(perms):
            self.context[i, np.arange(n) * n + perm] = 1.0

    def alpha(self, sect, rho):
        rho = np.clip(rho, 1e-15, 1.0)
        logcur = np.cumsum(np.log(rho) / self.omega[sect], axis=1)
        vals = np.concatenate([np.zeros((len(sect), 1)), logcur], axis=1)
        a = np.empty_like(vals)
        np.put_along_axis(a, self.perms[sect], np.exp(vals), axis=1)
        return a

    def integrand(self, sect, rho):
        """f/p_trop at a = A_sigma(rho), times P_trop(sigma): the weight under pure tropical sampling."""
        a = self.alpha(sect, rho)
        g = self.ts.g
        return g.f(a) * self.ts.I_trop / g.f_trop(a) * self.P_trop[sect]


class MomentumSectorTable(SectorTable):
    """Same sectors, but the weight also draws loop momenta k given a (momtrop.py)
    and multiplies by the numerator N(k) = g(k) prod D_e^nu_e. The k-step has no
    trainable parameters, so the variance gradient is unchanged; the flow learns
    the corrections averaged over k."""

    def __init__(self, momentum_tropical, seed=12345):
        super().__init__(momentum_tropical.ts)
        self.mt = momentum_tropical
        self.rng = np.random.default_rng(seed)

    def integrand(self, sect, rho):
        a = self.alpha(sect, rho)
        g = self.ts.g
        return (g.f(a) * self.ts.I_trop / g.f_trop(a) * self.P_trop[sect]
                * self.mt.numerator(a, self.rng))


class SectorHybrid(nn.Module):
    def __init__(self, table: SectorTable, **flow_kw):
        super().__init__()
        self.table = table
        n = table.ts.n
        self.logits = nn.Parameter(torch.from_numpy(np.log(table.P_trop)).clone())
        self.register_buffer("ctx", torch.from_numpy(table.context))
        self.flow = Flow(n - 1, n_context=n * n, **flow_kw)

    @torch.no_grad()
    def sample(self, N, generator):
        probs = torch.softmax(self.logits, 0)
        sect = torch.multinomial(probs, N, replacement=True, generator=generator)
        rho, logq = self.flow.sample(N, generator=generator, ctx=self.ctx[sect])
        return sect, rho, logq + torch.log(probs[sect])

    def log_q(self, sect, rho):
        return torch.log_softmax(self.logits, 0)[sect] + self.flow.log_q(rho, self.ctx[sect])

    def weights_batch(self, N, generator):
        sect, rho, logq = self.sample(N, generator)
        fx = self.table.integrand(sect.numpy(), rho.numpy())
        return sect, rho, torch.from_numpy(fx) / torch.exp(logq)


def train_sector_hybrid(ts=None, epochs=300, batch=4096, lr=3e-3, seed=0, log_every=50, table=None, **flow_kw):
    """Pass a TropicalSampler (parametric space) or a ready table, e.g. MomentumSectorTable."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SectorHybrid(table if table is not None else SectorTable(ts), **flow_kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for ep in range(epochs):
        sect, rho, w = model.weights_batch(batch, gen)
        w2 = (w**2).detach()
        loss = -(w2 * model.log_q(sect, rho)).mean() / w2.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            m = w.mean().item()
            print(f"    epoch {ep:4d}  est {m:+.6f}  rel sd/sample {(w.std() / abs(m)).item():8.3f}  ({time.time() - t0:5.1f}s)")
    return model


@torch.no_grad()
def sector_hybrid_weights(model, N, seed=1, chunk=65536):
    gen = torch.Generator().manual_seed(seed)
    return np.concatenate([model.weights_batch(min(chunk, N - i), gen)[2].numpy() for i in range(0, N, chunk)])
